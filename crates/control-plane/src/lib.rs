mod error;
mod migrations;
mod types;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;

use rusqlite::{params, Connection, OptionalExtension};
use shared::{
    canonical_agentic_training_stack_contract, canonical_observability_manifest,
    canonical_schema_manifest, canonical_workload_support_policy, checkpoint_promotion_policy_for,
    evaluate_checkpoint_promotion, validate_single_production_path, AdapterVersion,
    AgenticGateKind, AgenticGateResult, AgenticReplayStatus, AgenticRoleCoverageStatus,
    AgenticTrainingStatusResponse, ArtifactAccessMode, ArtifactAccessPolicyRecord,
    ArtifactChunkRecord, ArtifactCleanupRecord, ArtifactLineageRecord, ArtifactManifestRecord,
    ArtifactTierLocationRecord, ArtifactTransferSessionRecord, AuthorizationDecision,
    AuthorizationDeniedReason, AuthorizationRequest, AuthorizationStatus, CheckpointFallbackPlan,
    CheckpointFallbackReason, CheckpointPublicationRecord, CreateNetworkRequest,
    CreateNetworkResponse, DataLeaseState, DataRequeueReason, DatasetProgressCursorRecord,
    DatasetShard, DatasetShardLeaseRecord, DatasetShardState, DeviceConnectivityState,
    DeviceStatusUpdate, FailoverConfig, FailoverDecision, HeartbeatRequest, HeartbeatResponse,
    JobAssignmentStatus, JobSchedulerStatusResponse, JobTelemetrySnapshot, ListNetworksResponse,
    ModelVersion, NetworkConnectivity, NetworkInfo, NetworkSchedulerStatusResponse, PausePlan,
    PeerConnectivityPolicyRecord, PersistedCheckpointRecord, PersistedRolloutEngineStatusRecord,
    PersistedWorkSessionRecord, PlannerTelemetrySnapshot, ProviderTelemetrySnapshot,
    RecoveryEventRecord, RecoveryEventStatus, RecoveryFailureKind, RecoveryRetryStatus,
    RecoveryRoleState, RecoveryState, RecoveryStateMachineStatus, RecoveryTelemetry,
    RecoveryTelemetrySnapshot, RegisterDeviceRequest, RegisterDeviceResponse, RegroupStrategy,
    ReplayDedupRecordRow, ReplayTrace, ReplayTraceIndexRecord, ReplayTraceIngestionRecord,
    ReplayTraceState, RestoreOperationRecord, ResumeMode, ResumePlan, RetentionPolicyRecord,
    RoleGroupStatus, RoleKind, RolePermissionPolicyRecord, RolloutEngineStatus, RuntimeFamily,
    SchedulerBatchMetrics, SchedulerEventRecord, SchedulerEventStatus, SchedulerJobSummary,
    SchedulerReadinessStatus, SchedulerReadinessThresholds, SchedulerTelemetrySnapshot,
    SecuredResourceKind, SecurityCapability, SensitiveActionAuditEventRecord, SensitiveActionKind,
    StaleWorkAction, StaleWorkReclamationPlan, StateTransferPolicy, StructuredEvent,
    SubmitWorkRequest, SubmitWorkResponse, TrainingAssignmentBundle, TrainingJob,
    TransportTelemetrySnapshot, TransportTrafficClass, WorkAssignmentRecord, WorkJobStatusResponse,
    WorkLeaseRecord, WorkQueueEntryStatus, WorkSchedulingPolicy, WorkSessionStatus,
    WorkerTrustRecord, WorkloadKind,
};
use time::format_description::well_known::Rfc3339;
use time::{Duration, OffsetDateTime};

pub use error::{ControlPlaneError, ErrorCode, ErrorDetail, Result};
pub use types::{
    ArtifactInventoryStatus, ArtifactRegistration, CheckpointCustodyRecord,
    CheckpointLineageStatus, CheckpointRegistration, EventHistoryItem, PlannerStatusResponse,
    PoolStatusResponse, PoolWorkerStatus, RecoveryStatusResponse, RoleStatusResponse,
    RoleWorkerStatus, VersionPublicationKind, VersionPublicationRecord,
};

pub struct ControlPlane {
    conn: Mutex<Connection>,
}

impl ControlPlane {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let conn = Connection::open(path)?;
        Self::configure(&conn)?;
        let control_plane = Self {
            conn: Mutex::new(conn),
        };
        control_plane.migrate()?;
        Ok(control_plane)
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::configure(&conn)?;
        let control_plane = Self {
            conn: Mutex::new(conn),
        };
        control_plane.migrate()?;
        Ok(control_plane)
    }

    fn configure(conn: &Connection) -> Result<()> {
        conn.execute_batch("PRAGMA foreign_keys = ON;")?;
        Ok(())
    }

    pub fn migrate(&self) -> Result<()> {
        let now = now()?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute_batch(migrations::MIGRATIONS[0])?;
        for (index, migration) in migrations::MIGRATIONS.iter().enumerate() {
            let version = (index + 1) as i64;
            let exists: Option<i64> = conn
                .query_row(
                    "SELECT version FROM schema_migrations WHERE version = ?1",
                    [version],
                    |row| row.get(0),
                )
                .optional()?;
            if exists.is_none() {
                if index != 0 {
                    conn.execute_batch(migration)?;
                }
                migrations::apply_post_migration_steps(&conn, version)?;
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?1, ?2)",
                    params![version, now],
                )?;
            }
        }
        Ok(())
    }

    pub fn canonical_manifest(&self) -> shared::SchemaManifest {
        canonical_schema_manifest()
    }

    pub fn create_network(&self, request: CreateNetworkRequest) -> Result<CreateNetworkResponse> {
        let now = now()?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let exists: Option<String> = conn
            .query_row(
                "SELECT network_id FROM networks WHERE network_id = ?1",
                [request.network_id.as_str()],
                |row| row.get(0),
            )
            .optional()?;
        if exists.is_some() {
            return Err(ControlPlaneError::conflict(
                "network_exists",
                format!("network {} already exists", request.network_id),
            ));
        }

        conn.execute(
            "INSERT INTO networks (
                network_id, owner_user_id, name, status, created_at, connectivity_json, scheduling_policy_json, transport_policy_json
            ) VALUES (?1, ?2, ?3, 'ready', ?4, ?5, ?6, ?7)",
            params![
                request.network_id,
                request.owner_user_id,
                request.name,
                now,
                serde_json::to_string(&request.connectivity)?,
                serde_json::to_string(&request.scheduling_policy)?,
                serde_json::to_string(&request.transport_policy)?,
            ],
        )?;
        self.record_control_plane_event_locked(
            &conn,
            EventSeed {
                network_id: &request.network_id,
                job_id: None,
                session_id: None,
                device_id: None,
                role: None,
                event_kind: "network_created",
                detail: "network admitted to durable control plane",
            },
        )?;

        Ok(CreateNetworkResponse {
            success: true,
            network: NetworkInfo {
                network_id: request.network_id,
                name: request.name,
                owner_user_id: request.owner_user_id,
                created_at: now,
                connectivity: request.connectivity,
                scheduling_policy: request.scheduling_policy,
                transport_policy: request.transport_policy,
            },
        })
    }

    pub fn list_networks(&self) -> Result<ListNetworksResponse> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT network_id, name, owner_user_id, created_at, connectivity_json, scheduling_policy_json, transport_policy_json
             FROM networks ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(NetworkInfo {
                network_id: row.get(0)?,
                name: row.get(1)?,
                owner_user_id: row.get(2)?,
                created_at: row.get(3)?,
                connectivity: parse_json_column::<NetworkConnectivity>(row.get(4)?)?,
                scheduling_policy: parse_json_column::<WorkSchedulingPolicy>(row.get(5)?)?,
                transport_policy: parse_json_column(row.get(6)?)?,
            })
        })?;
        let networks = rows.collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(ListNetworksResponse {
            success: true,
            networks,
        })
    }

    pub fn publish_model_version(&self, version: ModelVersion) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO model_versions (
                model_version_id, model_family, base_model, revision, tokenizer_revision, parameter_count,
                precision, sequence_length, tags_json, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                version.model_version_id,
                version.model_family,
                version.base_model,
                version.revision,
                version.tokenizer_revision,
                version.parameter_count as i64,
                version.precision,
                version.sequence_length as i64,
                serde_json::to_string(&version.tags)?,
                version.created_at,
            ],
        )?;
        Ok(())
    }

    pub fn publish_adapter_version(&self, version: AdapterVersion) -> Result<()> {
        self.ensure_model_exists(&version.model_version_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO adapter_versions (
                adapter_version_id, model_version_id, adapter_kind, rank, alpha,
                target_modules_json, parameter_count, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                version.adapter_version_id,
                version.model_version_id,
                version.adapter_kind,
                version.rank as i64,
                version.alpha as i64,
                serde_json::to_string(&version.target_modules)?,
                version.parameter_count as i64,
                version.created_at,
            ],
        )?;
        Ok(())
    }

    pub fn register_device(
        &self,
        request: RegisterDeviceRequest,
    ) -> Result<RegisterDeviceResponse> {
        self.ensure_network_exists(&request.network_id)?;
        let now = now()?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO devices (
                device_id, network_id, name, peer_id, public_key_hex, status, capabilities_json,
                supported_roles_json, contributed_memory, last_seen_at, connectivity_state_json,
                listen_addrs_json, direct_candidates_json
            ) VALUES (?1, ?2, ?3, ?4, ?5, 'ready', ?6, ?7, ?8, ?9, NULL, '[]', '[]')
            ON CONFLICT(device_id) DO UPDATE SET
                network_id = excluded.network_id,
                name = excluded.name,
                peer_id = excluded.peer_id,
                public_key_hex = excluded.public_key_hex,
                status = 'ready',
                capabilities_json = excluded.capabilities_json,
                supported_roles_json = excluded.supported_roles_json,
                contributed_memory = excluded.contributed_memory,
                last_seen_at = excluded.last_seen_at",
            params![
                request.device_id,
                request.network_id,
                request.name,
                request.peer_id,
                encode_hex(&request.public_key),
                serde_json::to_string(&request.capabilities)?,
                serde_json::to_string(&request.supported_roles)?,
                request.contributed_memory.map(|value| value as i64),
                now,
            ],
        )?;
        self.record_control_plane_event_locked(
            &conn,
            EventSeed {
                network_id: &request.network_id,
                job_id: None,
                session_id: None,
                device_id: Some(&request.device_id),
                role: None,
                event_kind: "worker_registered",
                detail: "worker registration committed",
            },
        )?;

        Ok(RegisterDeviceResponse {
            success: true,
            certificate: None,
            connectivity: self.network_connectivity_locked(&conn, &request.network_id)?,
            message: Some("worker registered".to_string()),
            placement: None,
        })
    }

    pub fn heartbeat(
        &self,
        network_id: &str,
        device_id: &str,
        request: HeartbeatRequest,
    ) -> Result<HeartbeatResponse> {
        self.ensure_device_exists(network_id, device_id)?;
        let now = now()?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "UPDATE devices
             SET status = 'online',
                 last_seen_at = ?1,
                 connectivity_state_json = ?2,
                 listen_addrs_json = ?3,
                 direct_candidates_json = ?4
             WHERE network_id = ?5 AND device_id = ?6",
            params![
                now,
                serde_json::to_string(&request.connectivity_state)?,
                serde_json::to_string(&request.listen_addrs)?,
                serde_json::to_string(&request.direct_candidates)?,
                network_id,
                device_id,
            ],
        )?;
        self.record_control_plane_event_locked(
            &conn,
            EventSeed {
                network_id,
                job_id: None,
                session_id: None,
                device_id: Some(device_id),
                role: None,
                event_kind: "worker_heartbeat",
                detail: "heartbeat persisted",
            },
        )?;

        Ok(HeartbeatResponse {
            success: true,
            last_seen: now,
            connectivity_state: request.connectivity_state,
            listen_addrs: request.listen_addrs,
            direct_candidates: request.direct_candidates,
        })
    }

    pub fn register_dataset_shard(&self, shard: DatasetShard) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO dataset_shards (
                dataset_shard_id, dataset_id, split, format, sample_count, size_bytes,
                content_hash, storage_uri, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                shard.dataset_shard_id,
                shard.dataset_id,
                shard.split,
                shard.format,
                shard.sample_count as i64,
                shard.size_bytes as i64,
                shard.content_hash,
                shard.storage_uri,
                shard.created_at,
            ],
        )?;
        Ok(())
    }

    pub fn upsert_dataset_shard_lease(&self, lease: DatasetShardLeaseRecord) -> Result<()> {
        self.ensure_job_exists(&lease.job_id)?;
        self.ensure_work_session_exists(&lease.session_id)?;
        self.ensure_device_id_exists(&lease.owner_device_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO dataset_shard_leases (
                lease_id, dataset_shard_id, job_id, session_id, assignment_id,
                owner_device_id, owner_role, state, lease_epoch, cursor_id,
                lease_expires_at, last_heartbeat_at, requeue_reason, requeue_count, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
            ON CONFLICT(lease_id) DO UPDATE SET
                owner_device_id = excluded.owner_device_id,
                owner_role = excluded.owner_role,
                state = excluded.state,
                lease_epoch = excluded.lease_epoch,
                cursor_id = excluded.cursor_id,
                lease_expires_at = excluded.lease_expires_at,
                last_heartbeat_at = excluded.last_heartbeat_at,
                requeue_reason = excluded.requeue_reason,
                requeue_count = excluded.requeue_count,
                updated_at = excluded.updated_at",
            params![
                lease.lease_id,
                lease.dataset_shard_id,
                lease.job_id,
                lease.session_id,
                lease.assignment_id,
                lease.owner_device_id,
                serde_json::to_string(&lease.owner_role)?,
                serde_json::to_string(&lease.state)?,
                lease.lease_epoch as i64,
                lease.cursor_id,
                lease.lease_expires_at,
                lease.last_heartbeat_at,
                lease
                    .requeue_reason
                    .map(|value| serde_json::to_string(&value))
                    .transpose()?,
                lease.requeue_count as i64,
                lease.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn dataset_shard_leases(
        &self,
        dataset_shard_id: &str,
    ) -> Result<Vec<DatasetShardLeaseRecord>> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT lease_id, dataset_shard_id, job_id, session_id, assignment_id,
                    owner_device_id, owner_role, state, lease_epoch, cursor_id,
                    lease_expires_at, last_heartbeat_at, requeue_reason, requeue_count, updated_at
             FROM dataset_shard_leases
             WHERE dataset_shard_id = ?1
             ORDER BY updated_at ASC",
        )?;
        let rows = stmt.query_map([dataset_shard_id], |row| {
            Ok(DatasetShardLeaseRecord {
                lease_id: row.get(0)?,
                dataset_shard_id: row.get(1)?,
                job_id: row.get(2)?,
                session_id: row.get(3)?,
                assignment_id: row.get(4)?,
                owner_device_id: row.get(5)?,
                owner_role: parse_json_column(row.get(6)?)?,
                state: parse_json_column(row.get(7)?)?,
                lease_epoch: row.get::<_, i64>(8)? as u32,
                cursor_id: row.get(9)?,
                lease_expires_at: row.get(10)?,
                last_heartbeat_at: row.get(11)?,
                requeue_reason: parse_json_column_opt(row.get(12)?)?,
                requeue_count: row.get::<_, i64>(13)? as u32,
                updated_at: row.get(14)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    pub fn upsert_dataset_progress_cursor(
        &self,
        cursor: DatasetProgressCursorRecord,
    ) -> Result<()> {
        self.ensure_job_exists(&cursor.job_id)?;
        self.ensure_work_session_exists(&cursor.session_id)?;
        self.ensure_device_id_exists(&cursor.owner_device_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO dataset_progress_cursors (
                cursor_id, dataset_shard_id, job_id, session_id, assignment_id,
                owner_device_id, state, cursor_kind, next_sample_offset, consumed_samples,
                consumed_bytes, completed_epochs, last_sample_key, updated_at, completed_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
            ON CONFLICT(cursor_id) DO UPDATE SET
                owner_device_id = excluded.owner_device_id,
                state = excluded.state,
                cursor_kind = excluded.cursor_kind,
                next_sample_offset = excluded.next_sample_offset,
                consumed_samples = excluded.consumed_samples,
                consumed_bytes = excluded.consumed_bytes,
                completed_epochs = excluded.completed_epochs,
                last_sample_key = excluded.last_sample_key,
                updated_at = excluded.updated_at,
                completed_at = excluded.completed_at",
            params![
                cursor.cursor_id,
                cursor.dataset_shard_id,
                cursor.job_id,
                cursor.session_id,
                cursor.assignment_id,
                cursor.owner_device_id,
                serde_json::to_string(&cursor.state)?,
                serde_json::to_string(&cursor.cursor_kind)?,
                cursor.next_sample_offset as i64,
                cursor.consumed_samples as i64,
                cursor.consumed_bytes as i64,
                cursor.completed_epochs as i64,
                cursor.last_sample_key,
                cursor.updated_at,
                cursor.completed_at,
            ],
        )?;
        Ok(())
    }

    pub fn dataset_progress_cursors(
        &self,
        dataset_shard_id: &str,
    ) -> Result<Vec<DatasetProgressCursorRecord>> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT cursor_id, dataset_shard_id, job_id, session_id, assignment_id,
                    owner_device_id, state, cursor_kind, next_sample_offset, consumed_samples,
                    consumed_bytes, completed_epochs, last_sample_key, updated_at, completed_at
             FROM dataset_progress_cursors
             WHERE dataset_shard_id = ?1
             ORDER BY updated_at ASC",
        )?;
        let rows = stmt.query_map([dataset_shard_id], |row| {
            Ok(DatasetProgressCursorRecord {
                cursor_id: row.get(0)?,
                dataset_shard_id: row.get(1)?,
                job_id: row.get(2)?,
                session_id: row.get(3)?,
                assignment_id: row.get(4)?,
                owner_device_id: row.get(5)?,
                state: parse_json_column(row.get(6)?)?,
                cursor_kind: parse_json_column(row.get(7)?)?,
                next_sample_offset: row.get::<_, i64>(8)? as u64,
                consumed_samples: row.get::<_, i64>(9)? as u64,
                consumed_bytes: row.get::<_, i64>(10)? as u64,
                completed_epochs: row.get::<_, i64>(11)? as u32,
                last_sample_key: row.get(12)?,
                updated_at: row.get(13)?,
                completed_at: row.get(14)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    pub fn publish_version(&self, publication: VersionPublicationRecord) -> Result<()> {
        self.ensure_network_exists(&publication.network_id)?;
        self.ensure_device_exists(&publication.network_id, &publication.published_by_device_id)?;
        self.ensure_model_exists(&publication.model_version_id)?;
        if let Some(adapter_id) = publication.adapter_version_id.as_deref() {
            self.ensure_adapter_exists(adapter_id)?;
        }
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO version_publications (
                publication_id, network_id, publication_kind, model_version_id, adapter_version_id,
                published_by_device_id, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                publication.publication_id,
                publication.network_id,
                serde_json::to_string(&publication.publication_kind)?,
                publication.model_version_id,
                publication.adapter_version_id,
                publication.published_by_device_id,
                publication.created_at,
            ],
        )?;
        Ok(())
    }

    pub fn upsert_worker_trust(&self, trust: WorkerTrustRecord) -> Result<()> {
        self.ensure_device_exists(&trust.network_id, &trust.device_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO worker_trust_profiles (
                device_id, network_id, pool_id, trust_tier, attestation_mode,
                allow_public_peering, allow_untrusted_artifact_write, allowed_roles_json,
                allowed_workloads_json, verified_at, expires_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
            ON CONFLICT(device_id) DO UPDATE SET
                network_id = excluded.network_id,
                pool_id = excluded.pool_id,
                trust_tier = excluded.trust_tier,
                attestation_mode = excluded.attestation_mode,
                allow_public_peering = excluded.allow_public_peering,
                allow_untrusted_artifact_write = excluded.allow_untrusted_artifact_write,
                allowed_roles_json = excluded.allowed_roles_json,
                allowed_workloads_json = excluded.allowed_workloads_json,
                verified_at = excluded.verified_at,
                expires_at = excluded.expires_at",
            params![
                trust.device_id,
                trust.network_id,
                trust.pool_id,
                trust.trust_tier,
                trust.attestation_mode,
                trust.allow_public_peering,
                trust.allow_untrusted_artifact_write,
                serde_json::to_string(&trust.allowed_roles)?,
                serde_json::to_string(&trust.allowed_workloads)?,
                trust.verified_at,
                trust.expires_at,
            ],
        )?;
        Ok(())
    }

    pub fn upsert_role_permission_policy(&self, rule: RolePermissionPolicyRecord) -> Result<()> {
        self.ensure_network_exists(&rule.network_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO role_permission_policies (
                rule_id, network_id, role, allowed_capabilities_json, required_trust_tier,
                allowed_workloads_json, allow_cross_pool_claims, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            ON CONFLICT(rule_id) DO UPDATE SET
                network_id = excluded.network_id,
                role = excluded.role,
                allowed_capabilities_json = excluded.allowed_capabilities_json,
                required_trust_tier = excluded.required_trust_tier,
                allowed_workloads_json = excluded.allowed_workloads_json,
                allow_cross_pool_claims = excluded.allow_cross_pool_claims,
                updated_at = excluded.updated_at",
            params![
                rule.rule_id,
                rule.network_id,
                rule.role,
                serde_json::to_string(&rule.allowed_capabilities)?,
                rule.required_trust_tier,
                serde_json::to_string(&rule.allowed_workloads)?,
                rule.allow_cross_pool_claims,
                rule.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn upsert_artifact_access_policy(&self, policy: ArtifactAccessPolicyRecord) -> Result<()> {
        self.ensure_network_exists(&policy.network_id)?;
        self.ensure_secured_resource_exists(&policy.resource_kind, &policy.resource_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO artifact_access_policies (
                policy_id, network_id, resource_kind, resource_id, access_mode,
                allowed_roles_json, allowed_device_ids_json, allowed_job_ids_json,
                require_same_network, require_trusted_worker, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
            ON CONFLICT(policy_id) DO UPDATE SET
                network_id = excluded.network_id,
                resource_kind = excluded.resource_kind,
                resource_id = excluded.resource_id,
                access_mode = excluded.access_mode,
                allowed_roles_json = excluded.allowed_roles_json,
                allowed_device_ids_json = excluded.allowed_device_ids_json,
                allowed_job_ids_json = excluded.allowed_job_ids_json,
                require_same_network = excluded.require_same_network,
                require_trusted_worker = excluded.require_trusted_worker,
                updated_at = excluded.updated_at",
            params![
                policy.policy_id,
                policy.network_id,
                policy.resource_kind,
                policy.resource_id,
                policy.access_mode,
                serde_json::to_string(&policy.allowed_roles)?,
                serde_json::to_string(&policy.allowed_device_ids)?,
                serde_json::to_string(&policy.allowed_job_ids)?,
                policy.require_same_network,
                policy.require_trusted_worker,
                policy.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn upsert_peer_connectivity_policy(
        &self,
        policy: PeerConnectivityPolicyRecord,
    ) -> Result<()> {
        self.ensure_network_exists(&policy.network_id)?;
        self.ensure_device_exists(&policy.network_id, &policy.source_device_id)?;
        self.ensure_device_exists(&policy.network_id, &policy.target_device_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO peer_connectivity_policies (
                policy_id, network_id, source_device_id, target_device_id,
                direction, disposition, reason, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            ON CONFLICT(policy_id) DO UPDATE SET
                network_id = excluded.network_id,
                source_device_id = excluded.source_device_id,
                target_device_id = excluded.target_device_id,
                direction = excluded.direction,
                disposition = excluded.disposition,
                reason = excluded.reason,
                updated_at = excluded.updated_at",
            params![
                policy.policy_id,
                policy.network_id,
                policy.source_device_id,
                policy.target_device_id,
                policy.direction,
                policy.disposition,
                policy.reason,
                policy.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn security_audit_events(
        &self,
        network_id: &str,
    ) -> Result<Vec<SensitiveActionAuditEventRecord>> {
        self.ensure_network_exists(network_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        self.security_audit_events_locked(&conn, network_id)
    }

    pub fn authorized_artifact_inventory(
        &self,
        request: AuthorizationRequest,
        manifest_id: &str,
    ) -> Result<Option<ArtifactInventoryStatus>> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let manifest = self.artifact_manifest_locked(&conn, manifest_id)?;
        let Some(manifest) = manifest else {
            return Ok(None);
        };
        self.authorize_security_request_locked(
            &conn,
            &request,
            SensitiveActionKind::ReadArtifact,
            SecuredResourceKind::Checkpoint,
            &manifest.artifact_id,
            ArtifactAccessMode::Read,
        )?;
        let tier_locations = self.artifact_tier_locations_locked(&conn, manifest_id)?;
        let lineage = self.artifact_lineage_locked(&conn, &manifest.artifact_id)?;
        let retention_policies = self.retention_policies_locked(&conn, &manifest.artifact_id)?;
        let transfer_sessions = self.artifact_transfer_sessions_locked(&conn, manifest_id)?;
        let restore_operations = self.restore_operations_for_manifest_locked(&conn, manifest_id)?;
        Ok(Some(ArtifactInventoryStatus {
            manifest,
            tier_locations,
            lineage,
            retention_policies,
            transfer_sessions,
            restore_operations,
        }))
    }

    pub fn authorized_dataset_shard_leases(
        &self,
        request: AuthorizationRequest,
        dataset_shard_id: &str,
    ) -> Result<Vec<DatasetShardLeaseRecord>> {
        self.authorize_security_request(
            &request,
            SensitiveActionKind::ReadDatasetShard,
            SecuredResourceKind::DatasetShard,
            dataset_shard_id,
            ArtifactAccessMode::Read,
        )?;
        self.dataset_shard_leases(dataset_shard_id)
    }

    pub fn authorized_dataset_progress_cursors(
        &self,
        request: AuthorizationRequest,
        dataset_shard_id: &str,
    ) -> Result<Vec<DatasetProgressCursorRecord>> {
        self.authorize_security_request(
            &request,
            SensitiveActionKind::ReadDatasetShard,
            SecuredResourceKind::DatasetShard,
            dataset_shard_id,
            ArtifactAccessMode::Read,
        )?;
        self.dataset_progress_cursors(dataset_shard_id)
    }

    pub fn authorized_replay_trace(
        &self,
        request: AuthorizationRequest,
        replay_trace_id: &str,
    ) -> Result<Option<ReplayTrace>> {
        self.authorize_security_request(
            &request,
            SensitiveActionKind::ReadReplayTrace,
            SecuredResourceKind::ReplayTrace,
            replay_trace_id,
            ArtifactAccessMode::Read,
        )?;
        self.replay_trace(replay_trace_id)
    }

    pub fn authorize_peer_connection(
        &self,
        request: AuthorizationRequest,
    ) -> Result<AuthorizationDecision> {
        let target_device_id = request.target_device_id.clone().ok_or_else(|| {
            ControlPlaneError::rejected(
                "target_device_required",
                "peer connectivity decisions require a target device",
            )
        })?;
        self.ensure_device_exists(&request.network_id, &target_device_id)?;
        self.authorize_security_request(
            &request,
            SensitiveActionKind::ConnectPeer,
            SecuredResourceKind::PolicyDocument,
            &target_device_id,
            ArtifactAccessMode::Admin,
        )
    }

    pub fn submit_job(&self, request: SubmitWorkRequest) -> Result<SubmitWorkResponse> {
        self.ensure_device_exists(&request.network_id, &request.device_id)?;
        self.ensure_model_exists(&request.model_version_id)?;
        if let Some(adapter_id) = request.adapter_version_id.as_deref() {
            self.ensure_adapter_exists(adapter_id)?;
        }
        self.authorize_submit_request(&request)?;
        self.validate_submit_request(&request)?;

        let now = now()?;
        let job = TrainingJob {
            job_id: request.request_id.clone(),
            network_id: request.network_id.clone(),
            workload_kind: request.workload_kind,
            runtime_family: request.runtime_family,
            runtime_mode: request.runtime_mode,
            ownership_mode: request.ownership_mode,
            trainer_backend: request.trainer_backend,
            status: "queued".to_string(),
            model_version_id: request.model_version_id.clone(),
            adapter_version_id: request.adapter_version_id.clone(),
            dataset_shard_ids: request.dataset_shard_ids.clone(),
            replay_trace_ids: request.replay_trace_ids.clone(),
            required_roles: request.required_roles.clone(),
            target_global_batch_size: 1,
            target_micro_batch_size: 1,
            gradient_accumulation_steps: 1,
            max_steps: None,
            max_samples: None,
            created_at: now.clone(),
            updated_at: now.clone(),
        };
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO training_jobs (
                job_id, network_id, submitter_device_id, workload_kind, runtime_family,
                runtime_mode, ownership_mode, trainer_backend, status, model_version_id,
                adapter_version_id, dataset_shard_ids_json, replay_trace_ids_json,
                required_roles_json, target_global_batch_size, target_micro_batch_size,
                gradient_accumulation_steps, max_steps, max_samples, created_at, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21)",
            params![
                job.job_id,
                job.network_id,
                request.device_id,
                serde_json::to_string(&job.workload_kind)?,
                serde_json::to_string(&job.runtime_family)?,
                serde_json::to_string(&job.runtime_mode)?,
                serde_json::to_string(&job.ownership_mode)?,
                serde_json::to_string(&job.trainer_backend)?,
                job.status,
                job.model_version_id,
                job.adapter_version_id,
                serde_json::to_string(&job.dataset_shard_ids)?,
                serde_json::to_string(&job.replay_trace_ids)?,
                serde_json::to_string(&job.required_roles)?,
                job.target_global_batch_size as i64,
                job.target_micro_batch_size as i64,
                job.gradient_accumulation_steps as i64,
                job.max_steps.map(|value| value as i64),
                job.max_samples.map(|value| value as i64),
                job.created_at,
                job.updated_at,
            ],
        )?;
        conn.execute(
            "INSERT INTO planner_status (job_id, planner_status, planner_intent, plan_id, reason, updated_at)
             VALUES (?1, 'pending', 'initial_placement', NULL, NULL, ?2)",
            params![request.request_id, now],
        )?;
        conn.execute(
            "INSERT INTO recovery_status (job_id, recovery_state, reason, updated_at)
             VALUES (?1, 'healthy', NULL, ?2)",
            params![request.request_id, now],
        )?;
        self.record_control_plane_event_locked(
            &conn,
            EventSeed {
                network_id: &request.network_id,
                job_id: Some(&request.request_id),
                session_id: None,
                device_id: Some(&request.device_id),
                role: None,
                event_kind: "job_submitted",
                detail: "job admitted and queued for planning",
            },
        )?;
        self.record_sensitive_action_audit_locked(
            &conn,
            SensitiveActionAuditEventRecord {
                audit_id: format!("audit-submit-{}", request.request_id),
                network_id: request.network_id.clone(),
                action: "claim_role".to_string(),
                status: "allowed".to_string(),
                principal_device_id: Some(request.device_id.clone()),
                principal_user_id: None,
                resource_kind: None,
                resource_id: Some(request.request_id.clone()),
                policy_ids: request
                    .required_roles
                    .iter()
                    .map(|role| format!("submit:{}:{role:?}", request.request_id))
                    .collect(),
                occurred_at: now.clone(),
                detail: Some(
                    "job submission authorized by live role policy enforcement".to_string(),
                ),
            },
        )?;

        Ok(SubmitWorkResponse {
            success: true,
            job_id: request.request_id,
            status: "queued".to_string(),
            execution_plan: None,
            error: None,
        })
    }

    pub fn upsert_work_session(&self, session: PersistedWorkSessionRecord) -> Result<()> {
        self.ensure_job_exists(&session.job_id)?;
        self.ensure_device_id_exists(&session.state_owner_device_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO work_sessions (
                session_id, job_id, network_id, model_version_id, status, active_segment_id,
                state_owner_device_id, state_transfer_policy, state_sequence_position, last_error, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
            ON CONFLICT(session_id) DO UPDATE SET
                status = excluded.status,
                active_segment_id = excluded.active_segment_id,
                state_owner_device_id = excluded.state_owner_device_id,
                state_transfer_policy = excluded.state_transfer_policy,
                state_sequence_position = excluded.state_sequence_position,
                last_error = excluded.last_error,
                updated_at = excluded.updated_at",
            params![
                session.session_id,
                session.job_id,
                session.network_id,
                session.model_version_id,
                session.status,
                session.active_segment_id,
                session.state_owner_device_id,
                session.state_transfer_policy,
                session.state_sequence_position.map(|value| value as i64),
                session.last_error,
                session.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn upsert_work_assignment(
        &self,
        assignment: WorkAssignmentRecord,
        snapshot: shared::RoleAssignment,
    ) -> Result<()> {
        self.ensure_job_exists(&assignment.job_id)?;
        self.ensure_work_session_exists(&assignment.session_id)?;
        self.ensure_network_exists(&assignment.network_id)?;
        self.ensure_device_id_exists(&assignment.device_id)?;
        validate_assignment_snapshot(&assignment, &snapshot)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO work_assignments (
                assignment_id, job_id, session_id, network_id, device_id, segment_id,
                workload_kind, role, claim_mode, status, execution_plan_json,
                active_segment_json, created_at, assigned_at, lease_expires_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
            ON CONFLICT(assignment_id) DO UPDATE SET
                job_id = excluded.job_id,
                session_id = excluded.session_id,
                network_id = excluded.network_id,
                device_id = excluded.device_id,
                segment_id = excluded.segment_id,
                workload_kind = excluded.workload_kind,
                role = excluded.role,
                claim_mode = excluded.claim_mode,
                status = excluded.status,
                execution_plan_json = excluded.execution_plan_json,
                active_segment_json = excluded.active_segment_json,
                created_at = excluded.created_at,
                assigned_at = excluded.assigned_at,
                lease_expires_at = excluded.lease_expires_at",
            params![
                assignment.assignment_id,
                assignment.job_id,
                assignment.session_id,
                assignment.network_id,
                assignment.device_id,
                assignment.segment_id,
                serde_json::to_string(&assignment.workload_kind)?,
                serde_json::to_string(&assignment.role)?,
                serde_json::to_string(&assignment.claim_mode)?,
                assignment.status,
                serde_json::to_string(&snapshot.execution_plan)?,
                serde_json::to_string(&snapshot.active_segment)?,
                assignment.created_at,
                assignment.assigned_at,
                assignment.lease_expires_at,
            ],
        )?;
        Ok(())
    }

    pub fn upsert_work_lease(&self, lease: WorkLeaseRecord) -> Result<()> {
        self.ensure_job_exists(&lease.job_id)?;
        self.ensure_work_session_exists(&lease.session_id)?;
        self.ensure_network_exists(&lease.network_id)?;
        self.ensure_device_id_exists(&lease.device_id)?;
        self.ensure_work_assignment_exists(&lease.assignment_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO work_leases (
                lease_id, job_id, session_id, assignment_id, segment_id, network_id, device_id,
                workload_kind, role, status, lease_target_worker_count, lease_target_batch_size,
                lease_expires_at, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
            ON CONFLICT(lease_id) DO UPDATE SET
                job_id = excluded.job_id,
                session_id = excluded.session_id,
                assignment_id = excluded.assignment_id,
                segment_id = excluded.segment_id,
                network_id = excluded.network_id,
                device_id = excluded.device_id,
                workload_kind = excluded.workload_kind,
                role = excluded.role,
                status = excluded.status,
                lease_target_worker_count = excluded.lease_target_worker_count,
                lease_target_batch_size = excluded.lease_target_batch_size,
                lease_expires_at = excluded.lease_expires_at,
                updated_at = excluded.updated_at",
            params![
                lease.lease_id,
                lease.job_id,
                lease.session_id,
                lease.assignment_id,
                lease.segment_id,
                lease.network_id,
                lease.device_id,
                serde_json::to_string(&lease.workload_kind)?,
                serde_json::to_string(&lease.role)?,
                lease.status,
                lease.lease_target_worker_count.map(i64::from),
                lease.lease_target_batch_size.map(i64::from),
                lease.lease_expires_at,
                lease.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn training_assignment_bundle(
        &self,
        assignment_id: &str,
        lease_id: &str,
    ) -> Result<TrainingAssignmentBundle> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let job = self.training_job_locked(&conn, assignment_id, lease_id)?;
        let (assignment_record, assignment) = self
            .work_assignment_locked(&conn, assignment_id)?
            .ok_or_else(|| {
                ControlPlaneError::not_found(
                    "work_assignment_missing",
                    format!("assignment {assignment_id} not found"),
                )
            })?;
        let lease = self.work_lease_locked(&conn, lease_id)?.ok_or_else(|| {
            ControlPlaneError::not_found(
                "work_lease_missing",
                format!("lease {lease_id} not found"),
            )
        })?;
        if lease.assignment_id != assignment_id {
            return Err(ControlPlaneError::invalid(
                "work_lease_assignment_mismatch",
                format!(
                    "lease {} belongs to assignment {}, expected {}",
                    lease.lease_id, lease.assignment_id, assignment_id
                ),
            ));
        }
        if lease.segment_id != assignment.active_segment.segment_id
            || assignment_record.segment_id != assignment.active_segment.segment_id
        {
            return Err(ControlPlaneError::invalid(
                "work_segment_mismatch",
                format!(
                    "assignment {} active segment {} does not match persisted segment {}",
                    assignment_id,
                    assignment.active_segment.segment_id,
                    assignment_record.segment_id
                ),
            ));
        }
        let session = self
            .work_session_locked(&conn, &assignment_record.session_id)?
            .ok_or_else(|| {
                ControlPlaneError::not_found(
                    "work_session_missing",
                    format!("session {} not found", assignment_record.session_id),
                )
            })?;
        Ok(TrainingAssignmentBundle {
            job: job.clone(),
            assignment: assignment.clone(),
            lease: shared::WorkExecutionLease {
                lease_id: lease.lease_id,
                job_id: assignment.job_id.clone(),
                network_id: assignment.network_id.clone(),
                device_id: lease.device_id,
                model_version_id: job.model_version_id.clone(),
                adapter_version_id: job.adapter_version_id.clone(),
                lease_expires_at: lease
                    .lease_expires_at
                    .unwrap_or_else(|| session.updated_at.clone()),
                execution_plan: assignment.execution_plan,
                active_segment: assignment.active_segment,
                session: shared::WorkSessionLease {
                    session_id: session.session_id,
                    status: session.status,
                    active_segment_id: session.active_segment_id,
                    state_owner_device_id: session.state_owner_device_id,
                    updated_at: session.updated_at,
                },
            },
        })
    }

    pub fn record_training_assignment_launch_started(
        &self,
        assignment_id: &str,
        lease_id: &str,
        worker_id: &str,
    ) -> Result<()> {
        let now = now()?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let Some((assignment, _)) = self.work_assignment_locked(&conn, assignment_id)? else {
            return Err(ControlPlaneError::not_found(
                "work_assignment_missing",
                format!("assignment {assignment_id} not found"),
            ));
        };
        let Some(lease) = self.work_lease_locked(&conn, lease_id)? else {
            return Err(ControlPlaneError::not_found(
                "work_lease_missing",
                format!("lease {lease_id} not found"),
            ));
        };
        if lease.assignment_id != assignment_id {
            return Err(ControlPlaneError::invalid(
                "work_lease_assignment_mismatch",
                format!(
                    "lease {} belongs to assignment {}, expected {}",
                    lease.lease_id, lease.assignment_id, assignment_id
                ),
            ));
        }

        conn.execute(
            "UPDATE training_jobs
             SET status = 'running',
                 error = NULL,
                 updated_at = ?2
             WHERE job_id = ?1",
            params![assignment.job_id, now],
        )?;
        conn.execute(
            "UPDATE work_sessions
             SET status = 'running',
                 last_error = NULL,
                 updated_at = ?2
             WHERE session_id = ?1",
            params![assignment.session_id, now],
        )?;
        conn.execute(
            "UPDATE work_assignments
             SET status = 'running',
                 assigned_at = ?2
             WHERE assignment_id = ?1",
            params![assignment.assignment_id, now],
        )?;
        conn.execute(
            "UPDATE work_leases
             SET status = 'active',
                 updated_at = ?2
             WHERE lease_id = ?1",
            params![lease.lease_id, now],
        )?;
        self.record_control_plane_event_locked(
            &conn,
            EventSeed {
                network_id: &assignment.network_id,
                job_id: Some(&assignment.job_id),
                session_id: Some(&assignment.session_id),
                device_id: Some(&assignment.device_id),
                role: Some(assignment.role),
                event_kind: "training_assignment_launch_started",
                detail: &format!(
                    "assignment {} launched via worker {} lease {}",
                    assignment.assignment_id, worker_id, lease.lease_id
                ),
            },
        )?;
        Ok(())
    }

    pub fn record_training_assignment_launch_failed(
        &self,
        assignment_id: &str,
        lease_id: &str,
        error_message: &str,
    ) -> Result<()> {
        let now = now()?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let Some((assignment, _)) = self.work_assignment_locked(&conn, assignment_id)? else {
            return Err(ControlPlaneError::not_found(
                "work_assignment_missing",
                format!("assignment {assignment_id} not found"),
            ));
        };
        let Some(lease) = self.work_lease_locked(&conn, lease_id)? else {
            return Err(ControlPlaneError::not_found(
                "work_lease_missing",
                format!("lease {lease_id} not found"),
            ));
        };
        if lease.assignment_id != assignment_id {
            return Err(ControlPlaneError::invalid(
                "work_lease_assignment_mismatch",
                format!(
                    "lease {} belongs to assignment {}, expected {}",
                    lease.lease_id, lease.assignment_id, assignment_id
                ),
            ));
        }

        conn.execute(
            "UPDATE training_jobs
             SET status = 'failed',
                 error = ?2,
                 updated_at = ?3
             WHERE job_id = ?1",
            params![assignment.job_id, error_message, now],
        )?;
        conn.execute(
            "UPDATE work_sessions
             SET status = 'launch_failed',
                 last_error = ?2,
                 updated_at = ?3
             WHERE session_id = ?1",
            params![assignment.session_id, error_message, now],
        )?;
        conn.execute(
            "UPDATE work_assignments
             SET status = 'failed'
             WHERE assignment_id = ?1",
            params![assignment.assignment_id],
        )?;
        conn.execute(
            "UPDATE work_leases
             SET status = 'failed',
                 updated_at = ?2
             WHERE lease_id = ?1",
            params![lease.lease_id, now],
        )?;
        self.record_control_plane_event_locked(
            &conn,
            EventSeed {
                network_id: &assignment.network_id,
                job_id: Some(&assignment.job_id),
                session_id: Some(&assignment.session_id),
                device_id: Some(&assignment.device_id),
                role: Some(assignment.role),
                event_kind: "training_assignment_launch_failed",
                detail: error_message,
            },
        )?;
        Ok(())
    }

    pub fn record_training_assignment_runtime_heartbeat(
        &self,
        assignment_id: &str,
        lease_id: &str,
        observed_at: &str,
        lease_expires_at: &str,
    ) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let Some((assignment, _)) = self.work_assignment_locked(&conn, assignment_id)? else {
            return Err(ControlPlaneError::not_found(
                "work_assignment_missing",
                format!("assignment {assignment_id} not found"),
            ));
        };
        let Some(lease) = self.work_lease_locked(&conn, lease_id)? else {
            return Err(ControlPlaneError::not_found(
                "work_lease_missing",
                format!("lease {lease_id} not found"),
            ));
        };
        if lease.assignment_id != assignment_id {
            return Err(ControlPlaneError::invalid(
                "work_lease_assignment_mismatch",
                format!(
                    "lease {} belongs to assignment {}, expected {}",
                    lease.lease_id, lease.assignment_id, assignment_id
                ),
            ));
        }
        conn.execute(
            "UPDATE work_sessions
             SET updated_at = ?2
             WHERE session_id = ?1",
            params![assignment.session_id, observed_at],
        )?;
        conn.execute(
            "UPDATE work_assignments
             SET lease_expires_at = ?2
             WHERE assignment_id = ?1",
            params![assignment.assignment_id, lease_expires_at],
        )?;
        conn.execute(
            "UPDATE work_leases
             SET status = 'active',
                 lease_expires_at = ?2,
                 updated_at = ?3
             WHERE lease_id = ?1",
            params![lease.lease_id, lease_expires_at, observed_at],
        )?;
        Ok(())
    }

    pub fn record_training_assignment_runtime_progress(
        &self,
        assignment_id: &str,
        lease_id: &str,
        observed_at: &str,
        processed_items: Option<u32>,
        execution_time_ms: Option<u64>,
        output: Option<&str>,
    ) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let Some((assignment, _)) = self.work_assignment_locked(&conn, assignment_id)? else {
            return Err(ControlPlaneError::not_found(
                "work_assignment_missing",
                format!("assignment {assignment_id} not found"),
            ));
        };
        let Some(lease) = self.work_lease_locked(&conn, lease_id)? else {
            return Err(ControlPlaneError::not_found(
                "work_lease_missing",
                format!("lease {lease_id} not found"),
            ));
        };
        if lease.assignment_id != assignment_id {
            return Err(ControlPlaneError::invalid(
                "work_lease_assignment_mismatch",
                format!(
                    "lease {} belongs to assignment {}, expected {}",
                    lease.lease_id, lease.assignment_id, assignment_id
                ),
            ));
        }

        let (current_processed_items, current_execution_time_ms, current_output): (
            u32,
            u64,
            Option<String>,
        ) = conn.query_row(
            "SELECT processed_items, execution_time_ms, output
             FROM training_jobs WHERE job_id = ?1",
            [assignment.job_id.as_str()],
            |row| {
                Ok((
                    row.get::<_, i64>(0)? as u32,
                    row.get::<_, i64>(1)? as u64,
                    row.get::<_, Option<String>>(2)?,
                ))
            },
        )?;
        let next_processed_items = processed_items
            .map(|value| value.max(current_processed_items))
            .unwrap_or(current_processed_items);
        let next_execution_time_ms = execution_time_ms
            .map(|value| value.max(current_execution_time_ms))
            .unwrap_or(current_execution_time_ms);
        let next_output = output.map(ToString::to_string).or(current_output);

        conn.execute(
            "UPDATE training_jobs
             SET processed_items = ?2,
                 execution_time_ms = ?3,
                 output = ?4,
                 updated_at = ?5
             WHERE job_id = ?1",
            params![
                assignment.job_id,
                i64::from(next_processed_items),
                next_execution_time_ms as i64,
                next_output,
                observed_at,
            ],
        )?;
        conn.execute(
            "UPDATE work_sessions
             SET updated_at = ?2
             WHERE session_id = ?1",
            params![assignment.session_id, observed_at],
        )?;
        Ok(())
    }

    pub fn record_training_assignment_runtime_completed(
        &self,
        assignment_id: &str,
        lease_id: &str,
        observed_at: &str,
        message: Option<&str>,
    ) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let Some((assignment, _)) = self.work_assignment_locked(&conn, assignment_id)? else {
            return Err(ControlPlaneError::not_found(
                "work_assignment_missing",
                format!("assignment {assignment_id} not found"),
            ));
        };
        let Some(lease) = self.work_lease_locked(&conn, lease_id)? else {
            return Err(ControlPlaneError::not_found(
                "work_lease_missing",
                format!("lease {lease_id} not found"),
            ));
        };
        if lease.assignment_id != assignment_id {
            return Err(ControlPlaneError::invalid(
                "work_lease_assignment_mismatch",
                format!(
                    "lease {} belongs to assignment {}, expected {}",
                    lease.lease_id, lease.assignment_id, assignment_id
                ),
            ));
        }
        conn.execute(
            "UPDATE training_jobs
             SET status = 'completed',
                 error = NULL,
                 output = COALESCE(?2, output),
                 updated_at = ?3
             WHERE job_id = ?1",
            params![assignment.job_id, message, observed_at],
        )?;
        conn.execute(
            "UPDATE work_sessions
             SET status = 'completed',
                 last_error = NULL,
                 updated_at = ?2
             WHERE session_id = ?1",
            params![assignment.session_id, observed_at],
        )?;
        conn.execute(
            "UPDATE work_assignments
             SET status = 'completed'
             WHERE assignment_id = ?1",
            params![assignment.assignment_id],
        )?;
        conn.execute(
            "UPDATE work_leases
             SET status = 'completed',
                 updated_at = ?2
             WHERE lease_id = ?1",
            params![lease.lease_id, observed_at],
        )?;
        self.record_control_plane_event_locked(
            &conn,
            EventSeed {
                network_id: &assignment.network_id,
                job_id: Some(&assignment.job_id),
                session_id: Some(&assignment.session_id),
                device_id: Some(&assignment.device_id),
                role: Some(assignment.role),
                event_kind: "training_assignment_runtime_completed",
                detail: message.unwrap_or("trainer worker completed"),
            },
        )?;
        Ok(())
    }

    pub fn record_training_assignment_runtime_failed(
        &self,
        assignment_id: &str,
        lease_id: &str,
        observed_at: &str,
        error_message: &str,
    ) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let Some((assignment, _)) = self.work_assignment_locked(&conn, assignment_id)? else {
            return Err(ControlPlaneError::not_found(
                "work_assignment_missing",
                format!("assignment {assignment_id} not found"),
            ));
        };
        let Some(lease) = self.work_lease_locked(&conn, lease_id)? else {
            return Err(ControlPlaneError::not_found(
                "work_lease_missing",
                format!("lease {lease_id} not found"),
            ));
        };
        if lease.assignment_id != assignment_id {
            return Err(ControlPlaneError::invalid(
                "work_lease_assignment_mismatch",
                format!(
                    "lease {} belongs to assignment {}, expected {}",
                    lease.lease_id, lease.assignment_id, assignment_id
                ),
            ));
        }
        conn.execute(
            "UPDATE training_jobs
             SET status = 'failed',
                 error = ?2,
                 updated_at = ?3
             WHERE job_id = ?1",
            params![assignment.job_id, error_message, observed_at],
        )?;
        conn.execute(
            "UPDATE work_sessions
             SET status = 'failed',
                 last_error = ?2,
                 updated_at = ?3
             WHERE session_id = ?1",
            params![assignment.session_id, error_message, observed_at],
        )?;
        conn.execute(
            "UPDATE work_assignments
             SET status = 'failed'
             WHERE assignment_id = ?1",
            params![assignment.assignment_id],
        )?;
        conn.execute(
            "UPDATE work_leases
             SET status = 'failed',
                 updated_at = ?2
             WHERE lease_id = ?1",
            params![lease.lease_id, observed_at],
        )?;
        self.record_control_plane_event_locked(
            &conn,
            EventSeed {
                network_id: &assignment.network_id,
                job_id: Some(&assignment.job_id),
                session_id: Some(&assignment.session_id),
                device_id: Some(&assignment.device_id),
                role: Some(assignment.role),
                event_kind: "training_assignment_runtime_failed",
                detail: error_message,
            },
        )?;
        Ok(())
    }

    pub fn upsert_rollout_engine_status(
        &self,
        status: PersistedRolloutEngineStatusRecord,
    ) -> Result<()> {
        self.ensure_job_exists(&status.job_id)?;
        self.ensure_work_session_exists(&status.session_id)?;
        self.ensure_network_exists(&status.network_id)?;
        self.ensure_device_id_exists(&status.device_id)?;
        self.ensure_model_exists(&status.model_version_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO rollout_engine_status_snapshots (
                engine_id, device_id, job_id, session_id, network_id, group_id,
                execution_island_id, model_version_id, workload_kind, role, ring_position,
                assigned_capacity_units, backend_contract_hash, compatibility_class,
                fast_path_eligible, island_class, transport_tier, backend, backend_version,
                active_weight_version_label, bound_tokenizer_id, active_routing_artifact_id,
                determinism_mode, paused_request_count, resumed_request_count,
                active_batch_count, pending_prompt_count, draining, refit_in_progress,
                refit_method, refit_propagation_lag_ms, memory_regions_json, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26, ?27, ?28, ?29, ?30, ?31, ?32, ?33)
            ON CONFLICT(engine_id) DO UPDATE SET
                device_id = excluded.device_id,
                job_id = excluded.job_id,
                session_id = excluded.session_id,
                network_id = excluded.network_id,
                group_id = excluded.group_id,
                execution_island_id = excluded.execution_island_id,
                model_version_id = excluded.model_version_id,
                workload_kind = excluded.workload_kind,
                role = excluded.role,
                ring_position = excluded.ring_position,
                assigned_capacity_units = excluded.assigned_capacity_units,
                backend_contract_hash = excluded.backend_contract_hash,
                compatibility_class = excluded.compatibility_class,
                fast_path_eligible = excluded.fast_path_eligible,
                island_class = excluded.island_class,
                transport_tier = excluded.transport_tier,
                backend = excluded.backend,
                backend_version = excluded.backend_version,
                active_weight_version_label = excluded.active_weight_version_label,
                bound_tokenizer_id = excluded.bound_tokenizer_id,
                active_routing_artifact_id = excluded.active_routing_artifact_id,
                determinism_mode = excluded.determinism_mode,
                paused_request_count = excluded.paused_request_count,
                resumed_request_count = excluded.resumed_request_count,
                active_batch_count = excluded.active_batch_count,
                pending_prompt_count = excluded.pending_prompt_count,
                draining = excluded.draining,
                refit_in_progress = excluded.refit_in_progress,
                refit_method = excluded.refit_method,
                refit_propagation_lag_ms = excluded.refit_propagation_lag_ms,
                memory_regions_json = excluded.memory_regions_json,
                updated_at = excluded.updated_at",
            params![
                status.engine_id,
                status.device_id,
                status.job_id,
                status.session_id,
                status.network_id,
                status.group_id,
                status.execution_island_id,
                status.model_version_id,
                enum_json(status.workload_kind)?,
                enum_json(status.role)?,
                status.ring_position as i64,
                status.assigned_capacity_units as i64,
                status.backend_contract_hash,
                enum_json(status.compatibility_class)?,
                status.fast_path_eligible,
                enum_json(status.island_class)?,
                enum_json(status.transport_tier)?,
                status.backend,
                status.backend_version,
                status.active_weight_version_label,
                status.bound_tokenizer_id,
                status.active_routing_artifact_id,
                enum_json(status.determinism_mode)?,
                status.paused_request_count as i64,
                status.resumed_request_count as i64,
                status.active_batch_count as i64,
                status.pending_prompt_count as i64,
                status.draining,
                status.refit_in_progress,
                status.refit_method.map(enum_json).transpose()?,
                status.refit_propagation_lag_ms.map(|value| value as i64),
                serde_json::to_string(&status.memory_regions)?,
                status.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn register_replay_trace(&self, trace: ReplayTrace) -> Result<()> {
        self.ensure_job_exists(&trace.job_id)?;
        self.ensure_model_exists(&trace.actor_model_version_id)?;
        if let Some(model_id) = trace.reference_model_version_id.as_deref() {
            self.ensure_model_exists(model_id)?;
        }
        if let Some(model_id) = trace.reward_model_version_id.as_deref() {
            self.ensure_model_exists(model_id)?;
        }
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO replay_traces (
                replay_trace_id, job_id, rollout_session_id, actor_model_version_id,
                reference_model_version_id, reward_model_version_id, verifier_model_version_id,
                rollout_engine_id, rollout_backend, rollout_backend_version, precision_recipe,
                determinism_mode, max_logprob_drift_micros, parity_mitigation,
                routing_provenance_json, routing_artifact_id, sample_count, token_count,
                storage_uri, content_hash, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21)",
            params![
                trace.replay_trace_id,
                trace.job_id,
                trace.rollout_session_id,
                trace.actor_model_version_id,
                trace.reference_model_version_id,
                trace.reward_model_version_id,
                trace.verifier_model_version_id,
                trace.rollout_engine_id,
                trace.rollout_backend,
                trace.rollout_backend_version,
                trace.precision_recipe,
                serde_json::to_string(&trace.determinism_mode)?,
                trace.max_logprob_drift_micros as i64,
                serde_json::to_string(&trace.parity_mitigation)?,
                serde_json::to_string(&trace.routing_provenance)?,
                trace.routing_provenance.routing_artifact_id,
                trace.sample_count as i64,
                trace.token_count as i64,
                trace.storage_uri,
                trace.content_hash,
                trace.created_at,
            ],
        )?;
        Ok(())
    }

    pub fn upsert_replay_trace_ingestion(
        &self,
        ingestion: ReplayTraceIngestionRecord,
    ) -> Result<()> {
        self.ensure_job_exists(&ingestion.job_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO replay_trace_ingestions (
                ingestion_id, replay_trace_id, job_id, state, integrity_status,
                sample_count, token_count, actor_model_version_id, reference_model_version_id,
                reward_model_version_id, content_hash, storage_uri, indexed_at, created_at,
                updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
            ON CONFLICT(ingestion_id) DO UPDATE SET
                state = excluded.state,
                integrity_status = excluded.integrity_status,
                sample_count = excluded.sample_count,
                token_count = excluded.token_count,
                actor_model_version_id = excluded.actor_model_version_id,
                reference_model_version_id = excluded.reference_model_version_id,
                reward_model_version_id = excluded.reward_model_version_id,
                content_hash = excluded.content_hash,
                storage_uri = excluded.storage_uri,
                indexed_at = excluded.indexed_at,
                updated_at = excluded.updated_at",
            params![
                ingestion.ingestion_id,
                ingestion.replay_trace_id,
                ingestion.job_id,
                serde_json::to_string(&ingestion.state)?,
                serde_json::to_string(&ingestion.integrity_status)?,
                ingestion.sample_count as i64,
                ingestion.token_count as i64,
                ingestion.actor_model_version_id,
                ingestion.reference_model_version_id,
                ingestion.reward_model_version_id,
                ingestion.content_hash,
                ingestion.storage_uri,
                ingestion.indexed_at,
                ingestion.created_at,
                ingestion.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn replay_trace_ingestions(
        &self,
        replay_trace_id: &str,
    ) -> Result<Vec<ReplayTraceIngestionRecord>> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT ingestion_id, replay_trace_id, job_id, state, integrity_status,
                    sample_count, token_count, actor_model_version_id, reference_model_version_id,
                    reward_model_version_id, content_hash, storage_uri, indexed_at, created_at,
                    updated_at
             FROM replay_trace_ingestions
             WHERE replay_trace_id = ?1
             ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map([replay_trace_id], |row| {
            Ok(ReplayTraceIngestionRecord {
                ingestion_id: row.get(0)?,
                replay_trace_id: row.get(1)?,
                job_id: row.get(2)?,
                state: parse_json_column(row.get(3)?)?,
                integrity_status: parse_json_column(row.get(4)?)?,
                sample_count: row.get::<_, i64>(5)? as u64,
                token_count: row.get::<_, i64>(6)? as u64,
                actor_model_version_id: row.get(7)?,
                reference_model_version_id: row.get(8)?,
                reward_model_version_id: row.get(9)?,
                content_hash: row.get(10)?,
                storage_uri: row.get(11)?,
                indexed_at: row.get(12)?,
                created_at: row.get(13)?,
                updated_at: row.get(14)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    pub fn upsert_replay_trace_index(&self, index: ReplayTraceIndexRecord) -> Result<()> {
        self.ensure_job_exists(&index.job_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO replay_trace_indexes (
                index_id, replay_trace_id, job_id, state, integrity_status,
                actor_model_version_id, reference_model_version_id, reward_model_version_id,
                sample_count, token_count, content_hash, dedup_key, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
            ON CONFLICT(index_id) DO UPDATE SET
                state = excluded.state,
                integrity_status = excluded.integrity_status,
                actor_model_version_id = excluded.actor_model_version_id,
                reference_model_version_id = excluded.reference_model_version_id,
                reward_model_version_id = excluded.reward_model_version_id,
                sample_count = excluded.sample_count,
                token_count = excluded.token_count,
                content_hash = excluded.content_hash,
                dedup_key = excluded.dedup_key",
            params![
                index.index_id,
                index.replay_trace_id,
                index.job_id,
                serde_json::to_string(&index.state)?,
                serde_json::to_string(&index.integrity_status)?,
                index.actor_model_version_id,
                index.reference_model_version_id,
                index.reward_model_version_id,
                index.sample_count as i64,
                index.token_count as i64,
                index.content_hash,
                index.dedup_key,
                index.created_at,
            ],
        )?;
        Ok(())
    }

    pub fn replay_trace_indexes(
        &self,
        replay_trace_id: &str,
    ) -> Result<Vec<ReplayTraceIndexRecord>> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT index_id, replay_trace_id, job_id, state, integrity_status,
                    actor_model_version_id, reference_model_version_id, reward_model_version_id,
                    sample_count, token_count, content_hash, dedup_key, created_at
             FROM replay_trace_indexes
             WHERE replay_trace_id = ?1
             ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map([replay_trace_id], |row| {
            Ok(ReplayTraceIndexRecord {
                index_id: row.get(0)?,
                replay_trace_id: row.get(1)?,
                job_id: row.get(2)?,
                state: parse_json_column(row.get(3)?)?,
                integrity_status: parse_json_column(row.get(4)?)?,
                actor_model_version_id: row.get(5)?,
                reference_model_version_id: row.get(6)?,
                reward_model_version_id: row.get(7)?,
                sample_count: row.get::<_, i64>(8)? as u64,
                token_count: row.get::<_, i64>(9)? as u64,
                content_hash: row.get(10)?,
                dedup_key: row.get(11)?,
                created_at: row.get(12)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    pub fn register_replay_dedup_record(&self, record: ReplayDedupRecordRow) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO replay_dedup_records (
                dedup_id, replay_trace_id, scope, dedup_key, canonical_replay_trace_id,
                status, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            ON CONFLICT(dedup_id) DO UPDATE SET
                scope = excluded.scope,
                dedup_key = excluded.dedup_key,
                canonical_replay_trace_id = excluded.canonical_replay_trace_id,
                status = excluded.status",
            params![
                record.dedup_id,
                record.replay_trace_id,
                serde_json::to_string(&record.scope)?,
                record.dedup_key,
                record.canonical_replay_trace_id,
                record.status,
                record.created_at,
            ],
        )?;
        Ok(())
    }

    pub fn replay_dedup_records(&self, replay_trace_id: &str) -> Result<Vec<ReplayDedupRecordRow>> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT dedup_id, replay_trace_id, scope, dedup_key, canonical_replay_trace_id,
                    status, created_at
             FROM replay_dedup_records
             WHERE replay_trace_id = ?1
             ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map([replay_trace_id], |row| {
            Ok(ReplayDedupRecordRow {
                dedup_id: row.get(0)?,
                replay_trace_id: row.get(1)?,
                scope: parse_json_column(row.get(2)?)?,
                dedup_key: row.get(3)?,
                canonical_replay_trace_id: row.get(4)?,
                status: row.get(5)?,
                created_at: row.get(6)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    pub fn replay_trace(&self, replay_trace_id: &str) -> Result<Option<ReplayTrace>> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.query_row(
            "SELECT replay_trace_id, job_id, rollout_session_id, actor_model_version_id,
                    reference_model_version_id, reward_model_version_id, verifier_model_version_id,
                    rollout_engine_id, rollout_backend, rollout_backend_version, precision_recipe,
                    determinism_mode, max_logprob_drift_micros, parity_mitigation,
                    routing_provenance_json, routing_artifact_id, sample_count, token_count,
                    storage_uri, content_hash, created_at
             FROM replay_traces WHERE replay_trace_id = ?1",
            [replay_trace_id],
            |row| {
                Ok(ReplayTrace {
                    replay_trace_id: row.get(0)?,
                    job_id: row.get(1)?,
                    rollout_session_id: row.get(2)?,
                    actor_model_version_id: row.get(3)?,
                    reference_model_version_id: row.get(4)?,
                    reward_model_version_id: row.get(5)?,
                    verifier_model_version_id: row.get(6)?,
                    rollout_engine_id: row.get(7)?,
                    rollout_backend: row.get(8)?,
                    rollout_backend_version: row.get(9)?,
                    precision_recipe: row.get(10)?,
                    determinism_mode: parse_json_column(row.get(11)?)?,
                    max_logprob_drift_micros: row.get::<_, i64>(12)? as u64,
                    parity_mitigation: parse_json_column(row.get(13)?)?,
                    routing_provenance: parse_json_column(row.get(14)?)?,
                    sample_count: row.get::<_, i64>(16)? as u64,
                    token_count: row.get::<_, i64>(17)? as u64,
                    storage_uri: row.get(18)?,
                    content_hash: row.get(19)?,
                    created_at: row.get(20)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    pub fn register_checkpoint(&self, registration: CheckpointRegistration) -> Result<()> {
        if !registration.publications.is_empty() {
            let bundle = registration.promotion_bundle.as_ref().ok_or_else(|| {
                ControlPlaneError::rejected(
                    "checkpoint_promotion_bundle_required",
                    format!(
                        "checkpoint {} requires a passing evaluation bundle before publication",
                        registration.checkpoint.checkpoint_id
                    ),
                )
            })?;
            if bundle.checkpoint_id != registration.checkpoint.checkpoint_id {
                return Err(ControlPlaneError::rejected(
                    "checkpoint_promotion_checkpoint_mismatch",
                    format!(
                        "promotion bundle checkpoint {} does not match publication checkpoint {}",
                        bundle.checkpoint_id, registration.checkpoint.checkpoint_id
                    ),
                ));
            }
            if bundle.workload_kind != registration.checkpoint.workload_kind {
                return Err(ControlPlaneError::rejected(
                    "checkpoint_promotion_workload_mismatch",
                    format!(
                        "promotion bundle workload {:?} does not match checkpoint workload {:?}",
                        bundle.workload_kind, registration.checkpoint.workload_kind
                    ),
                ));
            }
            let policy = checkpoint_promotion_policy_for(registration.checkpoint.workload_kind);
            let outcome = evaluate_checkpoint_promotion(bundle, &policy);
            if !outcome.passed {
                return Err(ControlPlaneError::rejected(
                    "checkpoint_promotion_blocked",
                    format!(
                        "checkpoint {} failed promotion gate: {}",
                        registration.checkpoint.checkpoint_id,
                        outcome.failure_reasons.join("; ")
                    ),
                ));
            }
        }
        self.ensure_job_exists(&registration.checkpoint.job_id)?;
        self.ensure_device_id_exists(&registration.custody.custody_device_id)?;
        self.ensure_work_session_exists(&registration.checkpoint.session_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO checkpoints (
                checkpoint_id, job_id, session_id, model_version_id, adapter_version_id,
                workload_kind, role, state_sequence_position, size_bytes, content_hash,
                storage_uri, artifact_manifest_id, storage_tier, checksum_algorithm,
                parallelism_layout_json, restore_compatibility_json, custody_device_id, retention_class,
                retain_until, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20)",
            params![
                registration.checkpoint.checkpoint_id,
                registration.checkpoint.job_id,
                registration.checkpoint.session_id,
                registration.checkpoint.model_version_id,
                registration.checkpoint.adapter_version_id,
                serde_json::to_string(&registration.checkpoint.workload_kind)?,
                serde_json::to_string(&registration.checkpoint.role)?,
                registration
                    .checkpoint
                    .state_sequence_position
                    .map(|value| value as i64),
                registration.checkpoint.size_bytes as i64,
                registration.checkpoint.content_hash,
                registration.checkpoint.storage_uri,
                registration.checkpoint.artifact_manifest_id,
                registration.checkpoint.storage_tier,
                registration.checkpoint.checksum_algorithm,
                registration
                    .checkpoint
                    .parallelism_layout
                    .as_ref()
                    .map(serde_json::to_string)
                    .transpose()?,
                registration
                    .checkpoint
                    .restore_compatibility
                    .as_ref()
                    .map(serde_json::to_string)
                    .transpose()?,
                registration.custody.custody_device_id,
                registration.custody.retention_class,
                registration.custody.retain_until,
                registration.checkpoint.created_at,
            ],
        )?;
        if let Some(lineage) = registration.lineage {
            self.insert_artifact_lineage_locked(&conn, lineage)?;
        }
        for publication in registration.publications {
            self.insert_checkpoint_publication_locked(&conn, publication)?;
        }
        Ok(())
    }

    pub fn checkpoint_lineage(&self, job_id: &str) -> Result<Vec<CheckpointLineageStatus>> {
        self.ensure_job_exists(job_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT checkpoint_id, job_id, session_id, model_version_id, adapter_version_id,
                    workload_kind, role, state_sequence_position, size_bytes, content_hash,
                    storage_uri, artifact_manifest_id, storage_tier, checksum_algorithm,
                    parallelism_layout_json, restore_compatibility_json, custody_device_id,
                    retention_class, retain_until, created_at
             FROM checkpoints WHERE job_id = ?1 ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map([job_id], |row| {
            Ok((
                PersistedCheckpointRecord {
                    checkpoint_id: row.get(0)?,
                    job_id: row.get(1)?,
                    session_id: row.get(2)?,
                    model_version_id: row.get(3)?,
                    adapter_version_id: row.get(4)?,
                    workload_kind: parse_json_column::<WorkloadKind>(row.get(5)?)?,
                    role: parse_json_column::<RoleKind>(row.get(6)?)?,
                    state_sequence_position: row
                        .get::<_, Option<i64>>(7)?
                        .map(|value| value as u32),
                    size_bytes: row.get::<_, i64>(8)? as u64,
                    content_hash: row.get(9)?,
                    storage_uri: row.get(10)?,
                    artifact_manifest_id: row.get(11)?,
                    storage_tier: row.get(12)?,
                    checksum_algorithm: row.get(13)?,
                    parallelism_layout: parse_json_column_opt(row.get(14)?)?,
                    restore_compatibility: parse_json_column_opt(row.get(15)?)?,
                    created_at: row.get(19)?,
                },
                CheckpointCustodyRecord {
                    checkpoint_id: row.get(0)?,
                    custody_device_id: row.get(16)?,
                    retention_class: row.get(17)?,
                    retain_until: row.get(18)?,
                    updated_at: row.get(19)?,
                },
            ))
        })?;
        let mut output = Vec::new();
        for row in rows {
            let (checkpoint, custody) = row?;
            let publications =
                self.checkpoint_publications_locked(&conn, &checkpoint.checkpoint_id)?;
            let lineage = self.artifact_lineage_locked(&conn, &checkpoint.checkpoint_id)?;
            output.push(CheckpointLineageStatus {
                checkpoint,
                custody,
                lineage,
                publications,
            });
        }
        Ok(output)
    }

    pub fn register_artifact(&self, registration: ArtifactRegistration) -> Result<()> {
        self.ensure_job_exists(&registration.manifest.job_id)?;
        self.ensure_model_exists(&registration.manifest.model_version_id)?;
        self.ensure_device_id_exists(&registration.manifest.created_by_device_id)?;
        if let Some(adapter_version_id) = registration.manifest.adapter_version_id.as_deref() {
            self.ensure_adapter_exists(adapter_version_id)?;
        }
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO artifact_manifests (
                manifest_id, artifact_id, artifact_kind, artifact_format, job_id, workload_kind,
                role, model_version_id, adapter_version_id, created_by_device_id, size_bytes,
                chunk_size_bytes, checksum_algorithm, checksum_value, components_json,
                parallelism_layout_json, checkpoint_restore_compatibility_json, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)",
            params![
                registration.manifest.manifest_id,
                registration.manifest.artifact_id,
                serde_json::to_string(&registration.manifest.artifact_kind)?,
                serde_json::to_string(&registration.manifest.format)?,
                registration.manifest.job_id,
                serde_json::to_string(&registration.manifest.workload_kind)?,
                serde_json::to_string(&registration.manifest.role)?,
                registration.manifest.model_version_id,
                registration.manifest.adapter_version_id,
                registration.manifest.created_by_device_id,
                registration.manifest.size_bytes as i64,
                registration.manifest.chunk_size_bytes as i64,
                serde_json::to_string(&registration.manifest.checksum.algorithm)?,
                registration.manifest.checksum.value,
                serde_json::to_string(&registration.manifest.components)?,
                registration
                    .manifest
                    .parallelism_layout
                    .as_ref()
                    .map(serde_json::to_string)
                    .transpose()?,
                registration
                    .manifest
                    .checkpoint_restore_compatibility
                    .as_ref()
                    .map(serde_json::to_string)
                    .transpose()?,
                registration.manifest.created_at,
            ],
        )?;
        for chunk in &registration.manifest.chunks {
            self.insert_artifact_chunk_locked(&conn, &registration.manifest.manifest_id, chunk)?;
        }
        for tier_location in registration.tier_locations {
            self.insert_artifact_tier_location_locked(&conn, tier_location)?;
        }
        if let Some(lineage) = registration.lineage {
            self.insert_artifact_lineage_locked(&conn, lineage)?;
        }
        for retention in registration.retention_policies {
            self.upsert_retention_policy_locked(&conn, retention)?;
        }
        self.record_control_plane_event_locked(
            &conn,
            EventSeed {
                network_id: &self.job_network_id_locked(&conn, &registration.manifest.job_id)?,
                job_id: Some(&registration.manifest.job_id),
                session_id: None,
                device_id: Some(&registration.manifest.created_by_device_id),
                role: Some(registration.manifest.role),
                event_kind: "artifact_registered",
                detail: "artifact manifest committed",
            },
        )?;
        Ok(())
    }

    pub fn artifact_inventory(&self, manifest_id: &str) -> Result<Option<ArtifactInventoryStatus>> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let manifest = self.artifact_manifest_locked(&conn, manifest_id)?;
        let Some(manifest) = manifest else {
            return Ok(None);
        };
        let tier_locations = self.artifact_tier_locations_locked(&conn, manifest_id)?;
        let lineage = self.artifact_lineage_locked(&conn, &manifest.artifact_id)?;
        let retention_policies = self.retention_policies_locked(&conn, &manifest.artifact_id)?;
        let transfer_sessions = self.artifact_transfer_sessions_locked(&conn, manifest_id)?;
        let restore_operations = self.restore_operations_for_manifest_locked(&conn, manifest_id)?;
        Ok(Some(ArtifactInventoryStatus {
            manifest,
            tier_locations,
            lineage,
            retention_policies,
            transfer_sessions,
            restore_operations,
        }))
    }

    pub fn upsert_artifact_transfer_session(
        &self,
        session: ArtifactTransferSessionRecord,
    ) -> Result<()> {
        self.ensure_artifact_manifest_exists(&session.manifest_id)?;
        if let Some(checkpoint_id) = session.checkpoint_id.as_deref() {
            self.ensure_checkpoint_exists(checkpoint_id)?;
        }
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO artifact_transfer_sessions (
                transfer_session_id, artifact_id, checkpoint_id, manifest_id, artifact_kind,
                direction, status, source_tier, target_tier, bytes_total, bytes_transferred,
                next_chunk_index, resumable, resume_token, started_at, updated_at, last_error
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)
            ON CONFLICT(transfer_session_id) DO UPDATE SET
                status = excluded.status,
                source_tier = excluded.source_tier,
                target_tier = excluded.target_tier,
                bytes_total = excluded.bytes_total,
                bytes_transferred = excluded.bytes_transferred,
                next_chunk_index = excluded.next_chunk_index,
                resumable = excluded.resumable,
                resume_token = excluded.resume_token,
                started_at = excluded.started_at,
                updated_at = excluded.updated_at,
                last_error = excluded.last_error",
            params![
                session.transfer_session_id,
                session.artifact_id,
                session.checkpoint_id,
                session.manifest_id,
                serde_json::to_string(&session.artifact_kind)?,
                serde_json::to_string(&session.direction)?,
                session.status,
                session.source_tier.map(enum_json).transpose()?,
                session.target_tier.map(enum_json).transpose()?,
                session.bytes_total as i64,
                session.bytes_transferred as i64,
                session.next_chunk_index as i64,
                session.resumable,
                session.resume_token,
                session.started_at,
                session.updated_at,
                session.last_error,
            ],
        )?;
        Ok(())
    }

    pub fn artifact_transfer_sessions(
        &self,
        manifest_id: &str,
    ) -> Result<Vec<ArtifactTransferSessionRecord>> {
        self.ensure_artifact_manifest_exists(manifest_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        self.artifact_transfer_sessions_locked(&conn, manifest_id)
    }

    pub fn record_restore_operation(&self, restore: RestoreOperationRecord) -> Result<()> {
        self.ensure_checkpoint_exists(&restore.checkpoint_id)?;
        self.ensure_artifact_manifest_exists(&restore.manifest_id)?;
        self.ensure_device_id_exists(&restore.target_device_id)?;
        if let Some(session_id) = restore.session_id.as_deref() {
            self.ensure_work_session_exists(session_id)?;
        }
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO restore_operations (
                restore_operation_id, checkpoint_id, manifest_id, session_id, target_device_id,
                target_role, status, source_tier, bytes_total, bytes_restored,
                verified_chunk_count, require_integrity_verification, started_at, completed_at,
                last_error
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
            ON CONFLICT(restore_operation_id) DO UPDATE SET
                status = excluded.status,
                bytes_total = excluded.bytes_total,
                bytes_restored = excluded.bytes_restored,
                verified_chunk_count = excluded.verified_chunk_count,
                require_integrity_verification = excluded.require_integrity_verification,
                completed_at = excluded.completed_at,
                last_error = excluded.last_error",
            params![
                restore.restore_operation_id,
                restore.checkpoint_id,
                restore.manifest_id,
                restore.session_id,
                restore.target_device_id,
                serde_json::to_string(&restore.target_role)?,
                restore.status,
                serde_json::to_string(&restore.source_tier)?,
                restore.bytes_total as i64,
                restore.bytes_restored as i64,
                restore.verified_chunk_count as i64,
                restore.require_integrity_verification,
                restore.started_at,
                restore.completed_at,
                restore.last_error,
            ],
        )?;
        Ok(())
    }

    pub fn restore_operations(&self, checkpoint_id: &str) -> Result<Vec<RestoreOperationRecord>> {
        self.ensure_checkpoint_exists(checkpoint_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        self.restore_operations_for_checkpoint_locked(&conn, checkpoint_id)
    }

    pub fn upsert_retention_policy(&self, policy: RetentionPolicyRecord) -> Result<()> {
        self.ensure_artifact_exists(&policy.artifact_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        self.upsert_retention_policy_locked(&conn, policy)
    }

    pub fn retention_policies(&self, artifact_id: &str) -> Result<Vec<RetentionPolicyRecord>> {
        self.ensure_artifact_exists(artifact_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        self.retention_policies_locked(&conn, artifact_id)
    }

    pub fn record_artifact_cleanup(&self, run: ArtifactCleanupRecord) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO artifact_cleanup_runs (
                cleanup_run_id, scope, status, candidate_count, deleted_count,
                reclaimed_bytes, started_at, completed_at, last_error
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
            ON CONFLICT(cleanup_run_id) DO UPDATE SET
                status = excluded.status,
                candidate_count = excluded.candidate_count,
                deleted_count = excluded.deleted_count,
                reclaimed_bytes = excluded.reclaimed_bytes,
                completed_at = excluded.completed_at,
                last_error = excluded.last_error",
            params![
                run.cleanup_run_id,
                run.scope,
                run.status,
                run.candidate_count as i64,
                run.deleted_count as i64,
                run.reclaimed_bytes as i64,
                run.started_at,
                run.completed_at,
                run.last_error,
            ],
        )?;
        Ok(())
    }

    pub fn artifact_cleanup_runs(&self, scope: &str) -> Result<Vec<ArtifactCleanupRecord>> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT cleanup_run_id, scope, status, candidate_count, deleted_count,
                    reclaimed_bytes, started_at, completed_at, last_error
             FROM artifact_cleanup_runs WHERE scope = ?1 ORDER BY started_at ASC",
        )?;
        let rows = stmt.query_map([scope], |row| {
            Ok(ArtifactCleanupRecord {
                cleanup_run_id: row.get(0)?,
                scope: row.get(1)?,
                status: row.get(2)?,
                candidate_count: row.get::<_, i64>(3)? as u32,
                deleted_count: row.get::<_, i64>(4)? as u32,
                reclaimed_bytes: row.get::<_, i64>(5)? as u64,
                started_at: row.get(6)?,
                completed_at: row.get(7)?,
                last_error: row.get(8)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    pub fn planner_status(&self, job_id: &str) -> Result<PlannerStatusResponse> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.query_row(
            "SELECT planner_status, planner_intent, plan_id, reason, updated_at
             FROM planner_status WHERE job_id = ?1",
            [job_id],
            |row| {
                Ok(PlannerStatusResponse {
                    success: true,
                    job_id: job_id.to_string(),
                    planner_status: row.get(0)?,
                    planner_intent: row.get(1)?,
                    plan_id: row.get(2)?,
                    reason: row.get(3)?,
                    updated_at: row.get(4)?,
                })
            },
        )
        .optional()?
        .ok_or_else(|| {
            ControlPlaneError::not_found(
                "planner_status_missing",
                format!("job {} not found", job_id),
            )
        })
    }

    pub fn recovery_status(&self, job_id: &str) -> Result<RecoveryStatusResponse> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.query_row(
            "SELECT recovery_state, reason, updated_at FROM recovery_status WHERE job_id = ?1",
            [job_id],
            |row| {
                Ok(RecoveryStatusResponse {
                    success: true,
                    job_id: job_id.to_string(),
                    recovery_state: parse_recovery_state(row.get(0)?)?,
                    reason: row.get(1)?,
                    updated_at: row.get(2)?,
                })
            },
        )
        .optional()?
        .ok_or_else(|| {
            ControlPlaneError::not_found(
                "recovery_status_missing",
                format!("job {} not found", job_id),
            )
        })
    }

    pub fn pool_status(&self, network_id: &str) -> Result<PoolStatusResponse> {
        self.ensure_network_exists(network_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT device_id, name, peer_id, status, supported_roles_json, last_seen_at
             FROM devices WHERE network_id = ?1 ORDER BY last_seen_at DESC",
        )?;
        let rows = stmt.query_map([network_id], |row| {
            Ok(PoolWorkerStatus {
                device_id: row.get(0)?,
                name: row.get(1)?,
                peer_id: row.get(2)?,
                status: row.get(3)?,
                supported_roles: parse_json_column(row.get(4)?)?,
                last_seen_at: row.get(5)?,
            })
        })?;
        let workers = rows.collect::<std::result::Result<Vec<_>, _>>()?;
        let online_workers = workers
            .iter()
            .filter(|worker| matches!(worker.status.as_str(), "ready" | "online"))
            .count() as u32;
        let stale_workers = workers.len() as u32 - online_workers;
        Ok(PoolStatusResponse {
            success: true,
            network_id: network_id.to_string(),
            online_workers,
            stale_workers,
            workers,
        })
    }

    pub fn role_status(&self, network_id: &str, role: RoleKind) -> Result<RoleStatusResponse> {
        self.ensure_network_exists(network_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT device_id, status, supported_roles_json, last_seen_at
             FROM devices WHERE network_id = ?1",
        )?;
        let rows = stmt.query_map([network_id], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                parse_json_column::<Vec<RoleKind>>(row.get(2)?)?,
                row.get::<_, String>(3)?,
            ))
        })?;
        let mut workers = Vec::new();
        let mut registered_workers = 0_u32;
        let mut online_workers = 0_u32;
        for row in rows {
            let (device_id, status, roles, last_seen_at) = row?;
            if roles.contains(&role) {
                registered_workers += 1;
                if matches!(status.as_str(), "ready" | "online") {
                    online_workers += 1;
                }
                workers.push(RoleWorkerStatus {
                    device_id,
                    status,
                    last_seen_at,
                });
            }
        }
        Ok(RoleStatusResponse {
            success: true,
            network_id: network_id.to_string(),
            role,
            registered_workers,
            online_workers,
            workers,
        })
    }

    pub fn record_scheduler_event(&self, event: SchedulerEventRecord) -> Result<i64> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        conn.execute(
            "INSERT INTO scheduler_events (network_id, job_id, session_id, event_kind, detail, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                event.network_id,
                event.job_id,
                event.session_id,
                event.event_kind,
                event.detail,
                event.created_at,
            ],
        )?;
        let event_id = conn.last_insert_rowid();
        self.record_control_plane_event_locked(
            &conn,
            EventSeed {
                network_id: &event.network_id,
                job_id: event.job_id.as_deref(),
                session_id: event.session_id.as_deref(),
                device_id: None,
                role: None,
                event_kind: "scheduler_event_recorded",
                detail: "scheduler event persisted",
            },
        )?;
        Ok(event_id)
    }

    pub fn record_recovery_event(&self, event: RecoveryEventRecord) -> Result<i64> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let model_version_id = self
            .work_session_locked(&conn, &event.session_id)?
            .map(|session| session.model_version_id)
            .unwrap_or_default();
        conn.execute(
            "INSERT INTO recovery_events (
                network_id, job_id, session_id, model_version_id, workload_kind, role,
                role_state, failure_kind, group_id, device_id, event_kind, reason,
                previous_status, new_status, segment_id, checkpoint_id, stale_work_action,
                retry_attempt, cooldown_until, observed_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20)",
            params![
                event.network_id,
                event.job_id,
                event.session_id,
                model_version_id,
                serde_json::to_string(&event.workload_kind)?,
                serde_json::to_string(&event.role)?,
                serde_json::to_string(&event.role_state)?,
                serde_json::to_string(&event.failure_kind)?,
                event.group_id,
                event.device_id,
                event.event_kind,
                event.reason,
                Option::<String>::None,
                Option::<String>::None,
                event.segment_id,
                event.checkpoint_id,
                event.stale_work_action.map(enum_json).transpose()?,
                event.retry_attempt.map(|value| value as i64),
                event.cooldown_until,
                event.observed_at,
            ],
        )?;
        let event_id = conn.last_insert_rowid();
        let recovery_state = recovery_state_from_role_state(event.role_state);
        conn.execute(
            "UPDATE recovery_status
             SET recovery_state = ?1, reason = ?2, updated_at = ?3
             WHERE job_id = ?4",
            params![
                format_recovery_state(recovery_state),
                event.reason,
                event.observed_at,
                event.job_id,
            ],
        )?;
        self.record_control_plane_event_locked(
            &conn,
            EventSeed {
                network_id: &event.network_id,
                job_id: Some(&event.job_id),
                session_id: Some(&event.session_id),
                device_id: None,
                role: Some(event.role),
                event_kind: "recovery_event_recorded",
                detail: "recovery event persisted",
            },
        )?;
        Ok(event_id)
    }

    pub fn handle_role_loss(&self, event: RecoveryEventRecord) -> Result<FailoverDecision> {
        self.ensure_job_exists(&event.job_id)?;
        self.ensure_work_session_exists(&event.session_id)?;
        let network_id = event.network_id.clone();
        let job_id = event.job_id.clone();
        let session_id = event.session_id.clone();
        let observed_at = event.observed_at.clone();
        let failed_device_id = event.device_id.clone();
        let decision = {
            let conn = self.conn.lock().expect("control plane mutex poisoned");
            self.plan_failover_locked(&conn, &event)?
        };
        let requeued_dataset_shards = failed_device_id
            .as_deref()
            .map(|device_id| {
                self.requeue_dataset_shards_for_worker_loss(
                    &network_id,
                    &job_id,
                    &session_id,
                    device_id,
                    &observed_at,
                )
            })
            .transpose()?
            .unwrap_or(0);
        self.record_recovery_event(RecoveryEventRecord {
            role_state: decision.role_state,
            reason: Some(decision.reason.clone()),
            checkpoint_id: decision.checkpoint_fallback.checkpoint_id.clone(),
            stale_work_action: decision.stale_work.actions.first().copied(),
            retry_attempt: Some(decision.telemetry.retry.attempt),
            cooldown_until: decision.telemetry.retry.cooldown_until.clone(),
            ..event
        })?;
        if failed_device_id.is_some() {
            self.record_scheduler_event(SchedulerEventRecord {
                event_id: 0,
                network_id,
                job_id: Some(job_id),
                session_id: Some(session_id),
                event_kind: "dataset_shards_requeued_after_role_loss".to_string(),
                detail: Some(format!(
                    "{} dataset shard leases were requeued for scheduler recovery",
                    requeued_dataset_shards
                )),
                created_at: observed_at,
            })?;
        }
        Ok(decision)
    }

    pub fn event_history(&self, network_id: &str) -> Result<Vec<EventHistoryItem>> {
        self.ensure_network_exists(network_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT event_id, network_id, job_id, session_id, device_id, role, event_kind, detail, created_at
             FROM control_plane_events WHERE network_id = ?1 ORDER BY event_id ASC",
        )?;
        let rows = stmt.query_map([network_id], |row| {
            Ok(EventHistoryItem {
                event_id: row.get(0)?,
                network_id: row.get(1)?,
                job_id: row.get(2)?,
                session_id: row.get(3)?,
                device_id: row.get(4)?,
                role: match row.get::<_, Option<String>>(5)? {
                    Some(value) => Some(parse_json_column::<RoleKind>(value)?),
                    None => None,
                },
                event_kind: row.get(6)?,
                detail: row.get(7)?,
                created_at: row.get(8)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    pub fn job_status(&self, job_id: &str) -> Result<WorkJobStatusResponse> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let job = conn
            .query_row(
                "SELECT network_id, workload_kind, model_version_id, status, output, processed_items,
                        execution_time_ms, error
                 FROM training_jobs WHERE job_id = ?1",
                [job_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        parse_json_column::<WorkloadKind>(row.get(1)?)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, Option<String>>(4)?,
                        row.get::<_, i64>(5)? as u32,
                        row.get::<_, i64>(6)? as u64,
                        row.get::<_, Option<String>>(7)?,
                    ))
                },
            )
            .optional()?
            .ok_or_else(|| {
                ControlPlaneError::not_found("job_missing", format!("job {} not found", job_id))
            })?;
        let session = self.latest_work_session_for_job_locked(&conn, job_id)?;
        let active_segment_id = session
            .as_ref()
            .and_then(|record| record.active_segment_id.clone());
        Ok(WorkJobStatusResponse {
            success: true,
            observability_manifest_version: canonical_observability_manifest().schema_version,
            job_id: job_id.to_string(),
            network_id: job.0.clone(),
            workload_kind: job.1,
            model_version_id: job.2,
            status: job.3,
            output: job.4,
            processed_items: job.5,
            execution_time_ms: job.6,
            time_to_first_result_ms: None,
            active_segment_id,
            error: job.7,
            assignments: Vec::<JobAssignmentStatus>::new(),
            execution_plan: None,
            session: session
                .as_ref()
                .map(|record| self.build_work_session_status_locked(&conn, record))
                .transpose()?,
            job_telemetry: Some(JobTelemetrySnapshot {
                job_id: job_id.to_string(),
                network_id: job.0.clone(),
                workload_kind: job.1,
                version_skew_count: 0,
                replay_lag_items: 0,
                checkpoint_backlog_count: 0,
                recovery_inflight_count: 0,
                scheduler_blocked_count: 0,
                planner_replan_count: 0,
                tokens_per_second: None,
                updated_at: now()?,
            }),
            provider_telemetry: Vec::<ProviderTelemetrySnapshot>::new(),
            transport_telemetry: Some(TransportTelemetrySnapshot {
                network_id: job.0.clone(),
                queue_depth: 0,
                dropped_payload_count: 0,
                throttled_payload_count: 0,
                bytes_in_flight: 0,
                updated_at: now()?,
            }),
            checkpoint_telemetry: None,
            recovery_telemetry: Some(RecoveryTelemetrySnapshot {
                network_id: job.0.clone(),
                inflight_recoveries: 0,
                failed_recoveries: 0,
                cooldown_count: 0,
                recent_role_loss_count: 0,
                updated_at: now()?,
            }),
            observability_events: Vec::<StructuredEvent>::new(),
        })
    }

    pub fn scheduler_status(&self, network_id: &str) -> Result<NetworkSchedulerStatusResponse> {
        self.ensure_network_exists(network_id)?;
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT job_id, model_version_id, workload_kind, status, processed_items, updated_at
             FROM training_jobs WHERE network_id = ?1 ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map([network_id], |row| {
            Ok(SchedulerJobSummary {
                job_id: row.get(0)?,
                model_version_id: row.get(1)?,
                workload_kind: parse_json_column::<WorkloadKind>(row.get(2)?)?,
                status: row.get(3)?,
                active_segment_id: None,
                processed_items: row.get::<_, i64>(4)? as u32,
                updated_at: row.get(5)?,
            })
        })?;
        let jobs = rows.collect::<std::result::Result<Vec<_>, _>>()?;
        let queued = jobs.iter().filter(|job| job.status == "queued").count() as u32;
        let active = jobs.iter().filter(|job| job.status == "running").count() as u32;

        Ok(NetworkSchedulerStatusResponse {
            success: true,
            observability_manifest_version: canonical_observability_manifest().schema_version,
            network_id: network_id.to_string(),
            jobs,
            metrics: SchedulerBatchMetrics {
                work_queue_depth: queued + active,
                runnable_work_items: queued,
                blocked_work_items: 0,
                leased_work_items: 0,
                active_work_items: active,
                blocked_on_dataset_items: 0,
                blocked_on_transfer_items: 0,
                items_with_batch_telemetry: 0,
                peak_batch_size: None,
                peak_active_work_items: None,
                deferred_work_items: 0,
                state_residency_slice_count: 0,
                remote_state_residency_slice_count: 0,
                pinned_state_residency_slice_count: 0,
                evictable_state_residency_slice_count: 0,
                state_cached_items: 0,
                state_payload_bytes: 0,
                state_transfer_count: 0,
                active_state_transfer_count: 0,
                state_transfer_bytes_total: 0,
                state_transfer_bytes_transferred: 0,
                checkpoint_fallback_transfer_count: 0,
                checkpoint_fallback_rate: 0.0,
                checkpoint_handoff_transfer_count: 0,
                live_state_handoff_transfer_count: 0,
                recent_recovery_event_count: 0,
                recent_recovery_failure_count: 0,
                recent_recovery_sample_count: 0,
                recent_avg_recovery_latency_ms: None,
                recent_peak_recovery_latency_ms: None,
                recent_degraded_session_count: 0,
                recent_avg_degraded_duration_ms: None,
                recent_peak_degraded_duration_ms: None,
            },
            readiness: SchedulerReadinessStatus {
                ready: true,
                blockers: Vec::new(),
                thresholds: SchedulerReadinessThresholds {
                    max_checkpoint_fallback_rate: 0.05,
                    max_recent_recovery_failures: 1,
                    max_peak_recovery_latency_ms: 30_000,
                    min_peak_batch_size: 1,
                },
            },
            work_queue: Vec::<WorkQueueEntryStatus>::new(),
            role_groups: self.role_group_statuses_locked(&conn, network_id)?,
            state_residency: Vec::new(),
            recovery_events: self.recovery_events_locked(&conn, network_id)?,
            scheduler_events: self.scheduler_events_locked(&conn, network_id)?,
            planner_telemetry: Some(PlannerTelemetrySnapshot {
                network_id: network_id.to_string(),
                planning_attempt_count: 0,
                invalid_plan_rejection_count: 0,
                mixed_provider_plan_count: 0,
                checkpoint_locality_mismatch_count: 0,
                updated_at: now()?,
            }),
            scheduler_telemetry: Some(SchedulerTelemetrySnapshot {
                network_id: network_id.to_string(),
                runnable_work_items: queued,
                blocked_work_items: 0,
                leased_work_items: 0,
                fairness_soft_cap_hits: 0,
                stale_policy_rejection_count: 0,
                updated_at: now()?,
            }),
            provider_telemetry: Vec::<ProviderTelemetrySnapshot>::new(),
            transport_telemetry: Some(TransportTelemetrySnapshot {
                network_id: network_id.to_string(),
                queue_depth: queued + active,
                dropped_payload_count: 0,
                throttled_payload_count: 0,
                bytes_in_flight: 0,
                updated_at: now()?,
            }),
            checkpoint_telemetry: None,
            recovery_telemetry: Some(RecoveryTelemetrySnapshot {
                network_id: network_id.to_string(),
                inflight_recoveries: 0,
                failed_recoveries: 0,
                cooldown_count: 0,
                recent_role_loss_count: 0,
                updated_at: now()?,
            }),
            observability_events: Vec::<StructuredEvent>::new(),
        })
    }

    pub fn job_scheduler_status(&self, job_id: &str) -> Result<JobSchedulerStatusResponse> {
        let job = self.job_status(job_id)?;
        let scheduler = self.scheduler_status(&job.network_id)?;
        Ok(JobSchedulerStatusResponse {
            success: true,
            observability_manifest_version: scheduler.observability_manifest_version,
            job_id: job.job_id,
            network_id: job.network_id,
            model_version_id: job.model_version_id,
            workload_kind: job.workload_kind,
            status: job.status,
            active_segment_id: None,
            processed_items: job.processed_items,
            updated_at: now()?,
            metrics: scheduler.metrics,
            readiness: scheduler.readiness,
            work_queue: scheduler.work_queue,
            role_groups: scheduler.role_groups,
            state_residency: scheduler.state_residency,
            recovery_events: scheduler
                .recovery_events
                .into_iter()
                .filter(|event| event.job_id == job_id)
                .collect(),
            scheduler_events: scheduler
                .scheduler_events
                .into_iter()
                .filter(|event| event.job_id.as_deref() == Some(job_id))
                .collect(),
            job_telemetry: job.job_telemetry,
            planner_telemetry: scheduler.planner_telemetry,
            scheduler_telemetry: scheduler.scheduler_telemetry,
            provider_telemetry: scheduler.provider_telemetry,
            transport_telemetry: scheduler.transport_telemetry,
            checkpoint_telemetry: scheduler.checkpoint_telemetry,
            recovery_telemetry: scheduler.recovery_telemetry,
            observability_events: scheduler.observability_events,
        })
    }

    pub fn agent_training_status(&self, job_id: &str) -> Result<AgenticTrainingStatusResponse> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let (network_id, workload_kind, dataset_shard_ids, required_roles) = conn
            .query_row(
                "SELECT network_id, workload_kind, dataset_shard_ids_json, required_roles_json
                 FROM training_jobs WHERE job_id = ?1",
                [job_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        parse_json_column::<WorkloadKind>(row.get(1)?)?,
                        parse_json_column::<Vec<String>>(row.get(2)?)?,
                        parse_json_column::<Vec<RoleKind>>(row.get(3)?)?,
                    ))
                },
            )
            .optional()?
            .ok_or_else(|| {
                ControlPlaneError::not_found("job_missing", format!("job {} not found", job_id))
            })?;

        let contract =
            canonical_agentic_training_stack_contract(workload_kind).ok_or_else(|| {
                ControlPlaneError::rejected(
                    "agentic_contract_missing",
                    format!(
                        "workload {:?} does not have a canonical agentic training contract",
                        workload_kind
                    ),
                )
            })?;

        let workload_label = enum_label(workload_kind)?;
        let minimum_trust_tier = enum_label(contract.sandbox.minimum_trust_tier)?;
        let required_attestation = enum_label(contract.sandbox.required_attestation)?;
        let devices = self.device_role_inventory_locked(&conn, &network_id)?;
        let role_coverage = contract
            .required_roles
            .iter()
            .map(|role| {
                let rules = self.role_permission_policies_locked(&conn, &network_id, role)?;
                let mut registered_workers = 0_u32;
                let mut online_workers = 0_u32;
                let mut trusted_workers = 0_u32;
                let mut attested_workers = 0_u32;
                let mut authorized_workers = 0_u32;

                for device in &devices {
                    if !device.roles.contains(role) {
                        continue;
                    }
                    registered_workers += 1;
                    if matches!(device.status.as_str(), "ready" | "online") {
                        online_workers += 1;
                    }

                    if let Some(trust) = device.trust.as_ref() {
                        if trust_tier_allows(&trust.trust_tier, &minimum_trust_tier)
                            && !trust.allow_untrusted_artifact_write
                        {
                            trusted_workers += 1;
                        }
                        if trust.attestation_mode == required_attestation {
                            attested_workers += 1;
                        }
                    }

                    if rules.iter().any(|rule| {
                        trust_tier_allows(
                            &device
                                .trust
                                .as_ref()
                                .map(|trust| trust.trust_tier.clone())
                                .unwrap_or_default(),
                            &rule.required_trust_tier,
                        ) && rule
                            .allowed_workloads
                            .iter()
                            .any(|item| item == &workload_label)
                    }) {
                        authorized_workers += 1;
                    }
                }

                Ok(AgenticRoleCoverageStatus {
                    role: *role,
                    registered_workers,
                    online_workers,
                    trusted_workers,
                    attested_workers,
                    authorized_workers,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let replay_traces = self.replay_traces_for_job_locked(&conn, job_id)?;
        let replay_ingestions = self.replay_trace_ingestions_for_job_locked(&conn, job_id)?;
        let replay_indexes = self.replay_trace_indexes_for_job_locked(&conn, job_id)?;
        let replay_status = AgenticReplayStatus {
            dataset_shard_count: dataset_shard_ids
                .len()
                .min(usize::try_from(u32::MAX).unwrap_or(usize::MAX))
                as u32,
            replay_trace_count: replay_traces
                .len()
                .min(usize::try_from(u32::MAX).unwrap_or(usize::MAX))
                as u32,
            indexed_replay_trace_count: replay_indexes
                .iter()
                .filter(|record| record.state == ReplayTraceState::Ready)
                .count()
                .min(usize::try_from(u32::MAX).unwrap_or(usize::MAX))
                as u32,
            integrity_verified_replay_count: replay_ingestions
                .iter()
                .filter(|record| {
                    record.state == ReplayTraceState::Ready
                        && record.integrity_status == shared::ReplayIntegrityStatus::Verified
                })
                .count()
                .min(usize::try_from(u32::MAX).unwrap_or(usize::MAX))
                as u32,
            reward_model_version_ids: unique_sorted_strings(
                replay_traces
                    .iter()
                    .filter_map(|trace| trace.reward_model_version_id.clone())
                    .collect(),
            ),
            verifier_model_version_ids: unique_sorted_strings(
                replay_traces
                    .iter()
                    .filter_map(|trace| trace.verifier_model_version_id.clone())
                    .collect(),
            ),
        };

        let required_class_set = network_transport_classes_locked(&conn, &network_id)?;
        let audits = self.security_audit_events_locked(&conn, &network_id)?;
        let release_policy = shared::canonical_release_readiness_policy();
        let scenario_matrix = shared::canonical_scenario_matrix();

        let gate_results = vec![
            AgenticGateResult {
                gate: AgenticGateKind::RolloutEnvironmentCoupling,
                status: if role_coverage.iter().all(|coverage| coverage.online_workers > 0) {
                    shared::GateStatus::Passing
                } else {
                    shared::GateStatus::Blocked
                },
                detail: "required rollout-side roles must all have online workers".to_string(),
            },
            AgenticGateResult {
                gate: AgenticGateKind::SyntheticDataReadiness,
                status: if replay_status.dataset_shard_count
                    >= contract.synthetic_data.minimum_dataset_shards
                    && replay_status.replay_trace_count
                        >= contract.synthetic_data.minimum_replay_traces
                    && (!contract.synthetic_data.require_indexed_replay
                        || replay_status.indexed_replay_trace_count
                            >= contract.synthetic_data.minimum_replay_traces)
                    && (!contract.synthetic_data.require_integrity_verified_replay
                        || replay_status.integrity_verified_replay_count
                            >= contract.synthetic_data.minimum_replay_traces)
                {
                    shared::GateStatus::Passing
                } else {
                    shared::GateStatus::Blocked
                },
                detail:
                    "dataset/replay lineage must exist with indexed, integrity-verified traces"
                        .to_string(),
            },
            AgenticGateResult {
                gate: AgenticGateKind::RewardVerifierConsistency,
                status: if (!contract.reward_verifier.require_reward_model
                    || !replay_status.reward_model_version_ids.is_empty())
                    && (!contract.reward_verifier.require_verifier_model
                        || !replay_status.verifier_model_version_ids.is_empty())
                    && (!contract
                        .reward_verifier
                        .require_uniform_reward_model_version
                        || replay_status.reward_model_version_ids.len() <= 1)
                    && (!contract
                        .reward_verifier
                        .require_uniform_verifier_model_version
                        || replay_status.verifier_model_version_ids.len() <= 1)
                {
                    shared::GateStatus::Passing
                } else if replay_status.replay_trace_count == 0 {
                    shared::GateStatus::Blocked
                } else {
                    shared::GateStatus::Failing
                },
                detail:
                    "reward and verifier model provenance must stay uniform across captured traces"
                        .to_string(),
            },
            AgenticGateResult {
                gate: AgenticGateKind::TransportCapacity,
                status: if contract
                    .transport
                    .required_traffic_classes
                    .iter()
                    .all(|class| required_class_set.contains(class))
                {
                    shared::GateStatus::Passing
                } else {
                    shared::GateStatus::Failing
                },
                detail:
                    "network transport policy must explicitly provision all required traffic classes"
                        .to_string(),
            },
            AgenticGateResult {
                gate: AgenticGateKind::SandboxPolicy,
                status: if role_coverage.iter().all(|coverage| {
                    coverage.online_workers > 0
                        && coverage.trusted_workers >= coverage.online_workers
                        && coverage.attested_workers >= coverage.online_workers
                        && (!contract.sandbox.require_role_authorization
                            || coverage.authorized_workers >= coverage.online_workers)
                }) && (!contract.sandbox.require_audit_trail || !audits.is_empty())
                {
                    shared::GateStatus::Passing
                } else {
                    shared::GateStatus::Failing
                },
                detail:
                    "online workers must satisfy attestation, trust-tier, authorization, and audit requirements"
                        .to_string(),
            },
            AgenticGateResult {
                gate: AgenticGateKind::TrustCoverage,
                status: if role_coverage
                    .iter()
                    .all(|coverage| coverage.trusted_workers > 0)
                {
                    shared::GateStatus::Passing
                } else {
                    shared::GateStatus::Blocked
                },
                detail: "every required role needs at least one trusted worker".to_string(),
            },
            AgenticGateResult {
                gate: AgenticGateKind::VerificationCoverage,
                status: if scenario_matrix.scenarios.iter().any(|scenario| {
                    scenario.workload_kind == workload_kind
                        && contract
                            .verification
                            .required_gates
                            .iter()
                            .all(|gate| scenario.required_gates.contains(gate))
                }) && release_policy.requirements.iter().any(|requirement| {
                    requirement.applies_to.contains(&workload_kind)
                        && contract
                            .verification
                            .required_gates
                            .contains(&requirement.gate)
                }) {
                    shared::GateStatus::Passing
                } else {
                    shared::GateStatus::Failing
                },
                detail:
                    "canonical scenarios and release policy must cover the workload's required gates"
                        .to_string(),
            },
        ];

        Ok(AgenticTrainingStatusResponse {
            success: true,
            job_id: job_id.to_string(),
            network_id,
            workload_kind,
            contract_version: contract.contract_version,
            required_roles: if required_roles.is_empty() {
                contract.required_roles
            } else {
                required_roles
            },
            role_coverage,
            replay_status,
            gate_results,
            observed_at: now()?,
        })
    }

    fn validate_submit_request(&self, request: &SubmitWorkRequest) -> Result<()> {
        if request.required_roles.is_empty() {
            return Err(ControlPlaneError::rejected(
                "missing_required_roles",
                "job submission requires explicit required roles",
            ));
        }
        let canonical_family = RuntimeFamily::for_workload(request.workload_kind);
        if request.runtime_family != canonical_family {
            return Err(ControlPlaneError::rejected(
                "runtime_family_mismatch",
                format!(
                    "{:?} must run on runtime family {:?}, got {:?}",
                    request.workload_kind, canonical_family, request.runtime_family
                ),
            ));
        }
        validate_single_production_path(
            request.workload_kind,
            request.runtime_mode,
            request.ownership_mode,
            request.trainer_backend,
        )
        .map_err(|violation| ControlPlaneError::rejected(violation.code, violation.message))?;

        let policy = canonical_workload_support_policy(request.workload_kind);
        for role in &policy.required_roles {
            if !request.required_roles.contains(role) {
                return Err(ControlPlaneError::rejected(
                    "missing_canonical_role",
                    format!(
                        "{:?} requires role {:?} to be declared at submission",
                        request.workload_kind, role
                    ),
                ));
            }
        }
        for role in &request.required_roles {
            if !policy.required_roles.contains(role) && !policy.optional_roles.contains(role) {
                return Err(ControlPlaneError::rejected(
                    "unsupported_role_for_workload",
                    format!(
                        "role {:?} is not part of the {:?} workload contract",
                        role, request.workload_kind
                    ),
                ));
            }
        }
        match request.workload_kind {
            WorkloadKind::Sft
            | WorkloadKind::AdapterSft
            | WorkloadKind::RewardModel
            | WorkloadKind::SyncTrain => {
                if request.dataset_shard_ids.is_empty() {
                    return Err(ControlPlaneError::rejected(
                        "dataset_required",
                        "dataset-backed workloads require published dataset shards",
                    ));
                }
            }
            WorkloadKind::Dpo | WorkloadKind::Orpo | WorkloadKind::Kto => {
                if request.dataset_shard_ids.is_empty() && request.replay_trace_ids.is_empty() {
                    return Err(ControlPlaneError::rejected(
                        "preference_input_required",
                        "preference workloads require dataset shards or replay traces",
                    ));
                }
            }
            WorkloadKind::OnlineDpo | WorkloadKind::RlLearn | WorkloadKind::AsyncTrain => {
                if request.replay_trace_ids.is_empty() {
                    return Err(ControlPlaneError::rejected(
                        "replay_required",
                        "replay-backed workloads require published replay traces",
                    ));
                }
            }
            WorkloadKind::Evaluation => {
                if request.dataset_shard_ids.is_empty() && request.replay_trace_ids.is_empty() {
                    return Err(ControlPlaneError::rejected(
                        "evaluation_input_required",
                        "evaluation requires dataset shards or replay traces",
                    ));
                }
            }
            WorkloadKind::RlRollout => {}
        }
        if request.workload_kind == WorkloadKind::AdapterSft && request.adapter_version_id.is_none()
        {
            return Err(ControlPlaneError::rejected(
                "adapter_required",
                "adapter_sft requires adapter_version_id",
            ));
        }
        for dataset_id in &request.dataset_shard_ids {
            if !self.dataset_exists(dataset_id)? {
                return Err(ControlPlaneError::rejected(
                    "dataset_missing",
                    format!("dataset shard {} is not published", dataset_id),
                ));
            }
        }
        for replay_id in &request.replay_trace_ids {
            if self.replay_trace(replay_id)?.is_none() {
                return Err(ControlPlaneError::rejected(
                    "replay_missing",
                    format!("replay trace {} is not registered", replay_id),
                ));
            }
        }
        Ok(())
    }

    fn authorize_submit_request(&self, request: &SubmitWorkRequest) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let workload_label = enum_label(request.workload_kind)?;
        let trust = self
            .worker_trust_profile_locked(&conn, &request.device_id)?
            .ok_or_else(|| {
                let error = ControlPlaneError::rejected(
                    "worker_trust_missing",
                    format!(
                        "device {} is missing an active worker trust profile",
                        request.device_id
                    ),
                );
                let _ = self.record_sensitive_action_audit_locked(
                    &conn,
                    SensitiveActionAuditEventRecord {
                        audit_id: format!("audit-deny-submit-{}", request.request_id),
                        network_id: request.network_id.clone(),
                        action: "claim_role".to_string(),
                        status: "denied".to_string(),
                        principal_device_id: Some(request.device_id.clone()),
                        principal_user_id: None,
                        resource_kind: None,
                        resource_id: Some(request.request_id.clone()),
                        policy_ids: Vec::new(),
                        occurred_at: now().unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string()),
                        detail: Some(
                            "job submission denied because trust profile is missing".to_string(),
                        ),
                    },
                );
                error
            })?;

        if trust.network_id != request.network_id {
            self.record_sensitive_action_audit_locked(
                &conn,
                SensitiveActionAuditEventRecord {
                    audit_id: format!("audit-deny-submit-{}", request.request_id),
                    network_id: request.network_id.clone(),
                    action: "claim_role".to_string(),
                    status: "denied".to_string(),
                    principal_device_id: Some(request.device_id.clone()),
                    principal_user_id: None,
                    resource_kind: None,
                    resource_id: Some(request.request_id.clone()),
                    policy_ids: Vec::new(),
                    occurred_at: now().unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string()),
                    detail: Some(
                        "job submission denied because trust profile targets another network"
                            .to_string(),
                    ),
                },
            )?;
            return Err(ControlPlaneError::rejected(
                "worker_trust_network_mismatch",
                format!(
                    "device {} trust profile does not apply to network {}",
                    request.device_id, request.network_id
                ),
            ));
        }

        for role in &request.required_roles {
            let role_label = enum_label(role)?;
            if !trust
                .allowed_roles
                .iter()
                .any(|allowed| allowed == &role_label)
            {
                self.audit_submit_denial_locked(
                    &conn,
                    request,
                    format!(
                        "role {:?} is not permitted for this worker trust profile",
                        role
                    ),
                    AuthorizationDeniedReason::RoleNotPermitted,
                    vec![format!("trust:{}", request.device_id)],
                )?;
                return Err(ControlPlaneError::rejected(
                    "role_not_permitted",
                    format!(
                        "device {} is not trusted for role {:?}",
                        request.device_id, role
                    ),
                ));
            }
            if !trust
                .allowed_workloads
                .iter()
                .any(|workload| workload == &workload_label)
            {
                self.audit_submit_denial_locked(
                    &conn,
                    request,
                    format!(
                        "workload {:?} is not permitted by worker trust profile",
                        request.workload_kind
                    ),
                    AuthorizationDeniedReason::WorkloadNotPermitted,
                    vec![format!("trust:{}", request.device_id)],
                )?;
                return Err(ControlPlaneError::rejected(
                    "workload_not_permitted",
                    format!(
                        "device {} is not trusted for workload {:?}",
                        request.device_id, request.workload_kind
                    ),
                ));
            }

            let rules = self.role_permission_policies_locked(&conn, &request.network_id, role)?;
            if rules.is_empty() {
                self.audit_submit_denial_locked(
                    &conn,
                    request,
                    format!("role {:?} has no live permission policy", role),
                    AuthorizationDeniedReason::RoleNotPermitted,
                    Vec::new(),
                )?;
                return Err(ControlPlaneError::rejected(
                    "role_policy_missing",
                    format!("role {:?} has no live permission policy", role),
                ));
            }

            let matched = rules.iter().find(|rule| {
                rule.allowed_capabilities
                    .iter()
                    .any(|cap| cap == &enum_label(SecurityCapability::ClaimRole).unwrap())
                    && trust_tier_allows(&trust.trust_tier, &rule.required_trust_tier)
                    && rule
                        .allowed_workloads
                        .iter()
                        .any(|workload| workload == &workload_label)
            });

            if let Some(rule) = matched {
                let policy_ids = vec![rule.rule_id.clone()];
                self.record_sensitive_action_audit_locked(
                    &conn,
                    SensitiveActionAuditEventRecord {
                        audit_id: format!("audit-allow-{}-{:?}", request.request_id, role),
                        network_id: request.network_id.clone(),
                        action: "claim_role".to_string(),
                        status: "allowed".to_string(),
                        principal_device_id: Some(request.device_id.clone()),
                        principal_user_id: None,
                        resource_kind: None,
                        resource_id: Some(request.request_id.clone()),
                        policy_ids,
                        occurred_at: now()?,
                        detail: Some(format!(
                            "job submission authorized for role {:?} and workload {:?}",
                            role, request.workload_kind
                        )),
                    },
                )?;
                continue;
            }

            self.audit_submit_denial_locked(
                &conn,
                request,
                format!(
                    "device {} lacks claim_role capability or sufficient trust tier for role {:?}",
                    request.device_id, role
                ),
                AuthorizationDeniedReason::TrustTierTooLow,
                rules.iter().map(|rule| rule.rule_id.clone()).collect(),
            )?;
            return Err(ControlPlaneError::rejected(
                "role_claim_denied",
                format!(
                    "device {} is not authorized to claim role {:?} for workload {:?}",
                    request.device_id, role, request.workload_kind
                ),
            ));
        }

        Ok(())
    }

    fn ensure_network_exists(&self, network_id: &str) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let exists: Option<String> = conn
            .query_row(
                "SELECT network_id FROM networks WHERE network_id = ?1",
                [network_id],
                |row| row.get(0),
            )
            .optional()?;
        if exists.is_none() {
            return Err(ControlPlaneError::not_found(
                "network_missing",
                format!("network {} not found", network_id),
            ));
        }
        Ok(())
    }

    fn ensure_device_exists(&self, network_id: &str, device_id: &str) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let exists: Option<String> = conn
            .query_row(
                "SELECT device_id FROM devices WHERE network_id = ?1 AND device_id = ?2",
                params![network_id, device_id],
                |row| row.get(0),
            )
            .optional()?;
        if exists.is_none() {
            return Err(ControlPlaneError::not_found(
                "device_missing",
                format!("device {} not found in network {}", device_id, network_id),
            ));
        }
        Ok(())
    }

    fn ensure_device_id_exists(&self, device_id: &str) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let exists: Option<String> = conn
            .query_row(
                "SELECT device_id FROM devices WHERE device_id = ?1",
                [device_id],
                |row| row.get(0),
            )
            .optional()?;
        if exists.is_none() {
            return Err(ControlPlaneError::not_found(
                "device_missing",
                format!("device {} is not registered", device_id),
            ));
        }
        Ok(())
    }

    fn ensure_model_exists(&self, model_version_id: &str) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let exists: Option<String> = conn
            .query_row(
                "SELECT model_version_id FROM model_versions WHERE model_version_id = ?1",
                [model_version_id],
                |row| row.get(0),
            )
            .optional()?;
        if exists.is_none() {
            return Err(ControlPlaneError::rejected(
                "model_missing",
                format!("model version {} is not published", model_version_id),
            ));
        }
        Ok(())
    }

    fn ensure_secured_resource_exists(&self, resource_kind: &str, resource_id: &str) -> Result<()> {
        match resource_kind {
            "model_version" => self.ensure_model_exists(resource_id),
            "adapter_version" => self.ensure_adapter_exists(resource_id),
            "dataset_shard" => {
                if self.dataset_exists(resource_id)? {
                    Ok(())
                } else {
                    Err(ControlPlaneError::not_found(
                        "dataset_missing",
                        format!("dataset shard {} is not published", resource_id),
                    ))
                }
            }
            "replay_trace" => {
                if self.replay_trace(resource_id)?.is_some() {
                    Ok(())
                } else {
                    Err(ControlPlaneError::not_found(
                        "replay_missing",
                        format!("replay trace {} is not registered", resource_id),
                    ))
                }
            }
            "checkpoint" => self.ensure_artifact_exists(resource_id),
            "policy_document" => Ok(()),
            other => Err(ControlPlaneError::rejected(
                "unsupported_secured_resource",
                format!(
                    "resource kind {} is not supported by control-plane security",
                    other
                ),
            )),
        }
    }

    fn ensure_adapter_exists(&self, adapter_version_id: &str) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let exists: Option<String> = conn
            .query_row(
                "SELECT adapter_version_id FROM adapter_versions WHERE adapter_version_id = ?1",
                [adapter_version_id],
                |row| row.get(0),
            )
            .optional()?;
        if exists.is_none() {
            return Err(ControlPlaneError::rejected(
                "adapter_missing",
                format!("adapter version {} is not published", adapter_version_id),
            ));
        }
        Ok(())
    }

    fn ensure_job_exists(&self, job_id: &str) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let exists: Option<String> = conn
            .query_row(
                "SELECT job_id FROM training_jobs WHERE job_id = ?1",
                [job_id],
                |row| row.get(0),
            )
            .optional()?;
        if exists.is_none() {
            return Err(ControlPlaneError::not_found(
                "job_missing",
                format!("job {} not found", job_id),
            ));
        }
        Ok(())
    }

    fn ensure_work_session_exists(&self, session_id: &str) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let exists: Option<String> = conn
            .query_row(
                "SELECT session_id FROM work_sessions WHERE session_id = ?1",
                [session_id],
                |row| row.get(0),
            )
            .optional()?;
        if exists.is_none() {
            return Err(ControlPlaneError::not_found(
                "session_missing",
                format!("work session {} not found", session_id),
            ));
        }
        Ok(())
    }

    fn ensure_work_assignment_exists(&self, assignment_id: &str) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let exists: Option<String> = conn
            .query_row(
                "SELECT assignment_id FROM work_assignments WHERE assignment_id = ?1",
                [assignment_id],
                |row| row.get(0),
            )
            .optional()?;
        if exists.is_none() {
            return Err(ControlPlaneError::not_found(
                "work_assignment_missing",
                format!("work assignment {} not found", assignment_id),
            ));
        }
        Ok(())
    }

    fn ensure_checkpoint_exists(&self, checkpoint_id: &str) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let exists: Option<String> = conn
            .query_row(
                "SELECT checkpoint_id FROM checkpoints WHERE checkpoint_id = ?1",
                [checkpoint_id],
                |row| row.get(0),
            )
            .optional()?;
        if exists.is_none() {
            return Err(ControlPlaneError::not_found(
                "checkpoint_missing",
                format!("checkpoint {} not found", checkpoint_id),
            ));
        }
        Ok(())
    }

    fn ensure_artifact_manifest_exists(&self, manifest_id: &str) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let exists: Option<String> = conn
            .query_row(
                "SELECT manifest_id FROM artifact_manifests WHERE manifest_id = ?1",
                [manifest_id],
                |row| row.get(0),
            )
            .optional()?;
        if exists.is_none() {
            return Err(ControlPlaneError::not_found(
                "artifact_manifest_missing",
                format!("artifact manifest {} not found", manifest_id),
            ));
        }
        Ok(())
    }

    fn ensure_artifact_exists(&self, artifact_id: &str) -> Result<()> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let exists: Option<String> = conn
            .query_row(
                "SELECT artifact_id FROM artifact_manifests WHERE artifact_id = ?1 LIMIT 1",
                [artifact_id],
                |row| row.get(0),
            )
            .optional()?;
        if exists.is_none() {
            return Err(ControlPlaneError::not_found(
                "artifact_missing",
                format!("artifact {} not found", artifact_id),
            ));
        }
        Ok(())
    }

    fn dataset_exists(&self, dataset_shard_id: &str) -> Result<bool> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let exists: Option<String> = conn
            .query_row(
                "SELECT dataset_shard_id FROM dataset_shards WHERE dataset_shard_id = ?1",
                [dataset_shard_id],
                |row| row.get(0),
            )
            .optional()?;
        Ok(exists.is_some())
    }

    fn network_connectivity_locked(
        &self,
        conn: &Connection,
        network_id: &str,
    ) -> Result<NetworkConnectivity> {
        let payload: String = conn.query_row(
            "SELECT connectivity_json FROM networks WHERE network_id = ?1",
            [network_id],
            |row| row.get(0),
        )?;
        Ok(serde_json::from_str(&payload)?)
    }

    fn job_network_id_locked(&self, conn: &Connection, job_id: &str) -> Result<String> {
        conn.query_row(
            "SELECT network_id FROM training_jobs WHERE job_id = ?1",
            [job_id],
            |row| row.get(0),
        )
        .map_err(Into::into)
    }

    fn insert_artifact_chunk_locked(
        &self,
        conn: &Connection,
        manifest_id: &str,
        chunk: &ArtifactChunkRecord,
    ) -> Result<()> {
        conn.execute(
            "INSERT INTO artifact_chunks (
                chunk_id, manifest_id, chunk_index, byte_offset, size_bytes,
                checksum_algorithm, checksum_value
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                chunk.chunk_id,
                manifest_id,
                chunk.chunk_index as i64,
                chunk.byte_offset as i64,
                chunk.size_bytes as i64,
                serde_json::to_string(&chunk.checksum.algorithm)?,
                chunk.checksum.value,
            ],
        )?;
        Ok(())
    }

    fn insert_artifact_tier_location_locked(
        &self,
        conn: &Connection,
        tier_location: ArtifactTierLocationRecord,
    ) -> Result<()> {
        conn.execute(
            "INSERT INTO artifact_tier_locations (
                tier_location_id, manifest_id, tier, storage_uri, content_hash, size_bytes,
                available, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                tier_location.tier_location_id,
                tier_location.manifest_id,
                serde_json::to_string(&tier_location.tier)?,
                tier_location.storage_uri,
                tier_location.content_hash,
                tier_location.size_bytes as i64,
                tier_location.available,
                tier_location.updated_at,
            ],
        )?;
        Ok(())
    }

    fn insert_checkpoint_publication_locked(
        &self,
        conn: &Connection,
        publication: CheckpointPublicationRecord,
    ) -> Result<()> {
        conn.execute(
            "INSERT INTO checkpoint_publications (
                publication_id, checkpoint_id, device_id, network_id, status, publication_uri, publication_tier, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                publication.publication_id,
                publication.checkpoint_id,
                publication.device_id,
                publication.network_id,
                publication.status,
                publication.publication_uri,
                publication.publication_tier,
                publication.created_at,
            ],
        )?;
        Ok(())
    }

    fn checkpoint_publications_locked(
        &self,
        conn: &Connection,
        checkpoint_id: &str,
    ) -> Result<Vec<CheckpointPublicationRecord>> {
        let mut stmt = conn.prepare(
            "SELECT publication_id, checkpoint_id, device_id, network_id, status, publication_uri, publication_tier, created_at
             FROM checkpoint_publications WHERE checkpoint_id = ?1 ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map([checkpoint_id], |row| {
            Ok(CheckpointPublicationRecord {
                publication_id: row.get(0)?,
                checkpoint_id: row.get(1)?,
                device_id: row.get(2)?,
                network_id: row.get(3)?,
                status: row.get(4)?,
                publication_uri: row.get(5)?,
                publication_tier: row.get(6)?,
                created_at: row.get(7)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn insert_artifact_lineage_locked(
        &self,
        conn: &Connection,
        lineage: ArtifactLineageRecord,
    ) -> Result<()> {
        conn.execute(
            "INSERT INTO artifact_lineage (
                lineage_id, artifact_id, artifact_kind, parent_artifact_id,
                source_job_id, source_kind, content_hash, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                lineage.lineage_id,
                lineage.artifact_id,
                lineage.artifact_kind,
                lineage.parent_artifact_id,
                lineage.source_job_id,
                lineage.source_kind,
                lineage.content_hash,
                lineage.created_at,
            ],
        )?;
        Ok(())
    }

    fn artifact_lineage_locked(
        &self,
        conn: &Connection,
        artifact_id: &str,
    ) -> Result<Option<ArtifactLineageRecord>> {
        conn.query_row(
            "SELECT lineage_id, artifact_id, artifact_kind, parent_artifact_id,
                    source_job_id, source_kind, content_hash, created_at
             FROM artifact_lineage WHERE artifact_id = ?1",
            [artifact_id],
            |row| {
                Ok(ArtifactLineageRecord {
                    lineage_id: row.get(0)?,
                    artifact_id: row.get(1)?,
                    artifact_kind: row.get(2)?,
                    parent_artifact_id: row.get(3)?,
                    source_job_id: row.get(4)?,
                    source_kind: row.get(5)?,
                    content_hash: row.get(6)?,
                    created_at: row.get(7)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    fn artifact_manifest_locked(
        &self,
        conn: &Connection,
        manifest_id: &str,
    ) -> Result<Option<ArtifactManifestRecord>> {
        let row = conn
            .query_row(
                "SELECT manifest_id, artifact_id, artifact_kind, artifact_format, job_id,
                    workload_kind, role, model_version_id, adapter_version_id,
                    created_by_device_id, size_bytes, chunk_size_bytes, checksum_algorithm,
                    checksum_value, components_json, parallelism_layout_json,
                    checkpoint_restore_compatibility_json, created_at
             FROM artifact_manifests WHERE manifest_id = ?1",
                [manifest_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, String>(4)?,
                        row.get::<_, String>(5)?,
                        row.get::<_, String>(6)?,
                        row.get::<_, String>(7)?,
                        row.get::<_, Option<String>>(8)?,
                        row.get::<_, String>(9)?,
                        row.get::<_, i64>(10)?,
                        row.get::<_, i64>(11)?,
                        row.get::<_, String>(12)?,
                        row.get::<_, String>(13)?,
                        row.get::<_, String>(14)?,
                        row.get::<_, Option<String>>(15)?,
                        row.get::<_, Option<String>>(16)?,
                        row.get::<_, String>(17)?,
                    ))
                },
            )
            .optional()?;
        let Some(row) = row else {
            return Ok(None);
        };
        let chunks = self.artifact_chunks_locked(conn, &row.0)?;
        Ok(Some(ArtifactManifestRecord {
            manifest_id: row.0,
            artifact_id: row.1,
            artifact_kind: parse_json_column(row.2)?,
            format: parse_json_column(row.3)?,
            job_id: row.4,
            workload_kind: parse_json_column(row.5)?,
            role: parse_json_column(row.6)?,
            model_version_id: row.7,
            adapter_version_id: row.8,
            created_by_device_id: row.9,
            size_bytes: row.10 as u64,
            chunk_size_bytes: row.11 as u64,
            checksum: shared::ArtifactChecksum {
                algorithm: parse_json_column(row.12)?,
                value: row.13,
            },
            components: parse_json_column(row.14)?,
            parallelism_layout: parse_json_column_opt(row.15)?,
            checkpoint_restore_compatibility: parse_json_column_opt(row.16)?,
            chunks,
            tiers: Vec::new(),
            created_at: row.17,
        }))
    }

    fn artifact_chunks_locked(
        &self,
        conn: &Connection,
        manifest_id: &str,
    ) -> Result<Vec<ArtifactChunkRecord>> {
        let mut stmt = conn.prepare(
            "SELECT chunk_id, chunk_index, byte_offset, size_bytes, checksum_algorithm,
                    checksum_value
             FROM artifact_chunks WHERE manifest_id = ?1 ORDER BY chunk_index ASC",
        )?;
        let rows = stmt.query_map([manifest_id], |row| {
            Ok(ArtifactChunkRecord {
                chunk_id: row.get(0)?,
                chunk_index: row.get::<_, i64>(1)? as u32,
                byte_offset: row.get::<_, i64>(2)? as u64,
                size_bytes: row.get::<_, i64>(3)? as u64,
                checksum: shared::ArtifactChecksum {
                    algorithm: parse_json_column(row.get(4)?)?,
                    value: row.get(5)?,
                },
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn artifact_tier_locations_locked(
        &self,
        conn: &Connection,
        manifest_id: &str,
    ) -> Result<Vec<ArtifactTierLocationRecord>> {
        let mut stmt = conn.prepare(
            "SELECT tier_location_id, manifest_id, tier, storage_uri, content_hash,
                    size_bytes, available, updated_at
             FROM artifact_tier_locations WHERE manifest_id = ?1 ORDER BY updated_at ASC",
        )?;
        let rows = stmt.query_map([manifest_id], |row| {
            Ok(ArtifactTierLocationRecord {
                tier_location_id: row.get(0)?,
                manifest_id: row.get(1)?,
                tier: parse_json_column(row.get(2)?)?,
                storage_uri: row.get(3)?,
                content_hash: row.get(4)?,
                size_bytes: row.get::<_, i64>(5)? as u64,
                available: row.get(6)?,
                updated_at: row.get(7)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn artifact_transfer_sessions_locked(
        &self,
        conn: &Connection,
        manifest_id: &str,
    ) -> Result<Vec<ArtifactTransferSessionRecord>> {
        let mut stmt = conn.prepare(
            "SELECT transfer_session_id, artifact_id, checkpoint_id, manifest_id, artifact_kind,
                    direction, status, source_tier, target_tier, bytes_total,
                    bytes_transferred, next_chunk_index, resumable, resume_token, started_at,
                    updated_at, last_error
             FROM artifact_transfer_sessions WHERE manifest_id = ?1 ORDER BY updated_at ASC",
        )?;
        let rows = stmt.query_map([manifest_id], |row| {
            Ok(ArtifactTransferSessionRecord {
                transfer_session_id: row.get(0)?,
                artifact_id: row.get(1)?,
                checkpoint_id: row.get(2)?,
                manifest_id: row.get(3)?,
                artifact_kind: parse_json_column(row.get(4)?)?,
                direction: parse_json_column(row.get(5)?)?,
                status: row.get(6)?,
                source_tier: parse_json_column_opt(row.get(7)?)?,
                target_tier: parse_json_column_opt(row.get(8)?)?,
                bytes_total: row.get::<_, i64>(9)? as u64,
                bytes_transferred: row.get::<_, i64>(10)? as u64,
                next_chunk_index: row.get::<_, i64>(11)? as u32,
                resumable: row.get(12)?,
                resume_token: row.get(13)?,
                started_at: row.get(14)?,
                updated_at: row.get(15)?,
                last_error: row.get(16)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn restore_operations_for_manifest_locked(
        &self,
        conn: &Connection,
        manifest_id: &str,
    ) -> Result<Vec<RestoreOperationRecord>> {
        let mut stmt = conn.prepare(
            "SELECT restore_operation_id, checkpoint_id, manifest_id, session_id, target_device_id,
                    target_role, status, source_tier, bytes_total, bytes_restored,
                    verified_chunk_count, require_integrity_verification, started_at,
                    completed_at, last_error
             FROM restore_operations WHERE manifest_id = ?1 ORDER BY started_at ASC",
        )?;
        let rows = stmt.query_map([manifest_id], |row| {
            Ok(RestoreOperationRecord {
                restore_operation_id: row.get(0)?,
                checkpoint_id: row.get(1)?,
                manifest_id: row.get(2)?,
                session_id: row.get(3)?,
                target_device_id: row.get(4)?,
                target_role: parse_json_column(row.get(5)?)?,
                status: row.get(6)?,
                source_tier: parse_json_column(row.get(7)?)?,
                bytes_total: row.get::<_, i64>(8)? as u64,
                bytes_restored: row.get::<_, i64>(9)? as u64,
                verified_chunk_count: row.get::<_, i64>(10)? as u32,
                require_integrity_verification: row.get(11)?,
                started_at: row.get(12)?,
                completed_at: row.get(13)?,
                last_error: row.get(14)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn restore_operations_for_checkpoint_locked(
        &self,
        conn: &Connection,
        checkpoint_id: &str,
    ) -> Result<Vec<RestoreOperationRecord>> {
        let mut stmt = conn.prepare(
            "SELECT restore_operation_id, checkpoint_id, manifest_id, session_id, target_device_id,
                    target_role, status, source_tier, bytes_total, bytes_restored,
                    verified_chunk_count, require_integrity_verification, started_at,
                    completed_at, last_error
             FROM restore_operations WHERE checkpoint_id = ?1 ORDER BY started_at ASC",
        )?;
        let rows = stmt.query_map([checkpoint_id], |row| {
            Ok(RestoreOperationRecord {
                restore_operation_id: row.get(0)?,
                checkpoint_id: row.get(1)?,
                manifest_id: row.get(2)?,
                session_id: row.get(3)?,
                target_device_id: row.get(4)?,
                target_role: parse_json_column(row.get(5)?)?,
                status: row.get(6)?,
                source_tier: parse_json_column(row.get(7)?)?,
                bytes_total: row.get::<_, i64>(8)? as u64,
                bytes_restored: row.get::<_, i64>(9)? as u64,
                verified_chunk_count: row.get::<_, i64>(10)? as u32,
                require_integrity_verification: row.get(11)?,
                started_at: row.get(12)?,
                completed_at: row.get(13)?,
                last_error: row.get(14)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn upsert_retention_policy_locked(
        &self,
        conn: &Connection,
        policy: RetentionPolicyRecord,
    ) -> Result<()> {
        conn.execute(
            "INSERT INTO retention_policies (
                policy_id, artifact_id, retention_class, keep_hot_until, keep_warm_until,
                delete_after, pinned, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            ON CONFLICT(policy_id) DO UPDATE SET
                retention_class = excluded.retention_class,
                keep_hot_until = excluded.keep_hot_until,
                keep_warm_until = excluded.keep_warm_until,
                delete_after = excluded.delete_after,
                pinned = excluded.pinned,
                updated_at = excluded.updated_at",
            params![
                policy.policy_id,
                policy.artifact_id,
                serde_json::to_string(&policy.retention_class)?,
                policy.keep_hot_until,
                policy.keep_warm_until,
                policy.delete_after,
                policy.pinned,
                policy.updated_at,
            ],
        )?;
        Ok(())
    }

    fn retention_policies_locked(
        &self,
        conn: &Connection,
        artifact_id: &str,
    ) -> Result<Vec<RetentionPolicyRecord>> {
        let mut stmt = conn.prepare(
            "SELECT policy_id, artifact_id, retention_class, keep_hot_until, keep_warm_until,
                    delete_after, pinned, updated_at
             FROM retention_policies WHERE artifact_id = ?1 ORDER BY updated_at ASC",
        )?;
        let rows = stmt.query_map([artifact_id], |row| {
            Ok(RetentionPolicyRecord {
                policy_id: row.get(0)?,
                artifact_id: row.get(1)?,
                retention_class: parse_json_column(row.get(2)?)?,
                keep_hot_until: row.get(3)?,
                keep_warm_until: row.get(4)?,
                delete_after: row.get(5)?,
                pinned: row.get(6)?,
                updated_at: row.get(7)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn scheduler_events_locked(
        &self,
        conn: &Connection,
        network_id: &str,
    ) -> Result<Vec<SchedulerEventStatus>> {
        let mut stmt = conn.prepare(
            "SELECT event_id, network_id, job_id, session_id, event_kind, detail, created_at
             FROM scheduler_events WHERE network_id = ?1 ORDER BY event_id ASC",
        )?;
        let rows = stmt.query_map([network_id], |row| {
            Ok(SchedulerEventStatus {
                event_id: row.get(0)?,
                network_id: row.get(1)?,
                job_id: row.get(2)?,
                session_id: row.get(3)?,
                device_id: None,
                segment_id: None,
                group_id: None,
                cohort_key: None,
                event_kind: row.get(4)?,
                queue_status: None,
                detail: row.get(5)?,
                lease_target_worker_count: None,
                lease_target_batch_size: None,
                created_at: row.get(6)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn recovery_events_locked(
        &self,
        conn: &Connection,
        network_id: &str,
    ) -> Result<Vec<RecoveryEventStatus>> {
        let mut stmt = conn.prepare(
            "SELECT event_id, session_id, job_id, model_version_id, workload_kind, role,
                    role_state, failure_kind, group_id, device_id, event_kind, reason,
                    previous_status, new_status, segment_id, checkpoint_id, stale_work_action,
                    retry_attempt, cooldown_until, observed_at
             FROM recovery_events WHERE network_id = ?1 ORDER BY event_id ASC",
        )?;
        let rows = stmt.query_map([network_id], |row| {
            Ok(RecoveryEventStatus {
                event_id: row.get(0)?,
                session_id: row.get(1)?,
                job_id: row.get(2)?,
                network_id: network_id.to_string(),
                model_version_id: row.get(3)?,
                workload_kind: parse_json_column::<WorkloadKind>(row.get(4)?)?,
                role: parse_json_column::<RoleKind>(row.get(5)?)?,
                role_state: parse_json_column::<RecoveryRoleState>(row.get(6)?)?,
                failure_kind: parse_json_column::<RecoveryFailureKind>(row.get(7)?)?,
                group_id: row.get(8)?,
                device_id: row.get(9)?,
                event_kind: row.get(10)?,
                reason: row.get(11)?,
                previous_status: row.get(12)?,
                new_status: row.get(13)?,
                segment_id: row.get(14)?,
                checkpoint_id: row.get(15)?,
                stale_work_action: parse_json_column_opt(row.get(16)?)?,
                retry_attempt: row.get::<_, Option<i64>>(17)?.map(|value| value as u32),
                cooldown_until: row.get(18)?,
                observed_at: row.get(19)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn plan_failover_locked(
        &self,
        conn: &Connection,
        event: &RecoveryEventRecord,
    ) -> Result<FailoverDecision> {
        let _session = self
            .work_session_locked(conn, &event.session_id)?
            .ok_or_else(|| {
                ControlPlaneError::not_found(
                    "session_missing",
                    format!("work session {} not found", event.session_id),
                )
            })?;
        let retry_attempt =
            self.recovery_attempt_count_locked(conn, &event.session_id, event.role)? + 1;
        let failover_config = FailoverConfig::default();
        let cooldown_until = OffsetDateTime::now_utc()
            .checked_add(Duration::seconds(i64::from(
                failover_config.cooldown_seconds,
            )))
            .unwrap_or_else(OffsetDateTime::now_utc)
            .format(&Rfc3339)?;
        let latest_checkpoint =
            self.latest_checkpoint_for_session_locked(conn, &event.session_id)?;
        let replacement_device = self.replacement_device_for_role_locked(
            conn,
            &event.network_id,
            event.role,
            event.device_id.as_deref(),
        )?;
        let (role_state, resume_mode) = recovery_mode_for(event.role, event.failure_kind);
        let recovery_state = recovery_state_from_role_state(role_state);
        let checkpoint_required = matches!(
            resume_mode,
            ResumeMode::RequiresCheckpointTransfer | ResumeMode::RequiresPartialReplay
        );
        let strategy = if let Some(device_id) = replacement_device.clone() {
            RegroupStrategy::Replace {
                lost_device_ids: event.device_id.clone().into_iter().collect(),
                replacement_device_ids: vec![device_id.clone()],
            }
        } else if matches!(resume_mode, ResumeMode::Immediate) {
            RegroupStrategy::Shrink {
                removed_device_ids: event.device_id.clone().into_iter().collect(),
            }
        } else {
            RegroupStrategy::Fail {
                lost_device_ids: event.device_id.clone().into_iter().collect(),
            }
        };
        let checkpoint_fallback_reason = checkpoint_required.then_some(match event.failure_kind {
            RecoveryFailureKind::CheckpointWriteFailed => CheckpointFallbackReason::WriterLost,
            RecoveryFailureKind::CheckpointRestoreFailed => {
                CheckpointFallbackReason::RestoreCorruptionDetected
            }
            _ => CheckpointFallbackReason::LiveStateUnavailable,
        });
        let checkpoint_id = latest_checkpoint
            .as_ref()
            .map(|checkpoint| checkpoint.checkpoint_id.clone());
        let source_device_id = latest_checkpoint
            .as_ref()
            .map(|checkpoint| checkpoint.custody_device_id.clone());
        let pause_reason = format!(
            "recovery handling for {:?} {:?}",
            event.role, event.failure_kind
        );

        Ok(FailoverDecision {
            workload_kind: event.workload_kind,
            role: event.role,
            failure_kind: event.failure_kind,
            recovery_state,
            role_state,
            strategy,
            recovery: RecoveryStateMachineStatus {
                role: event.role,
                state: role_state,
                failure_kind: event.failure_kind,
                lost_device_id: event.device_id.clone(),
                checkpoint_id: checkpoint_id.clone(),
            },
            pause: PausePlan {
                required: true,
                session_status: Some("paused".to_string()),
                work_queue_status: Some("recovery_blocked".to_string()),
                clear_lease: true,
                reason: Some(pause_reason.clone()),
            },
            resume: ResumePlan {
                mode: resume_mode,
                session_status: Some(
                    match recovery_state {
                        RecoveryState::Healthy => "healthy",
                        RecoveryState::ResumeReady => "resume_ready",
                        RecoveryState::Paused => "resume_ready",
                        RecoveryState::Failed => "failed",
                    }
                    .to_string(),
                ),
                work_queue_status: Some(match resume_mode {
                    ResumeMode::RequiresPartialReplay => "requeued".to_string(),
                    ResumeMode::RequiresCheckpointTransfer => {
                        "awaiting_checkpoint_restore".to_string()
                    }
                    ResumeMode::Immediate => "resume_ready".to_string(),
                    ResumeMode::None => "unchanged".to_string(),
                    ResumeMode::RequiresLiveStateTransfer => "awaiting_live_state".to_string(),
                    ResumeMode::ManualIntervention => "manual_intervention".to_string(),
                }),
                next_state_owner_device_id: replacement_device.clone(),
            },
            stale_work: StaleWorkReclamationPlan {
                actions: stale_work_actions_for(event.role, event.failure_kind),
                lease_ids_to_clear: vec![format!("lease:{}", event.session_id)],
                segment_ids_to_requeue: event.segment_id.clone().into_iter().collect(),
                transfer_ids_to_abort: if checkpoint_required {
                    vec![format!("transfer:{}", event.session_id)]
                } else {
                    Vec::new()
                },
            },
            checkpoint_fallback: CheckpointFallbackPlan {
                required: checkpoint_required,
                checkpoint_id: checkpoint_id.clone(),
                source_device_id,
                target_device_id: replacement_device.clone(),
                reason: checkpoint_fallback_reason,
            },
            telemetry: RecoveryTelemetry {
                degraded: recovery_state != RecoveryState::Healthy,
                operator_visible_reason: pause_reason.clone(),
                retry: RecoveryRetryStatus {
                    attempt: retry_attempt,
                    max_attempts: failover_config.max_retry_attempts,
                    next_retry_after_seconds: failover_config.retry_backoff_seconds,
                    cooldown_until: Some(cooldown_until.clone()),
                },
                timeline: vec![shared::RecoveryTimelineEvent {
                    sequence: retry_attempt,
                    state: role_state,
                    observed_at: event.observed_at.clone(),
                    detail: pause_reason.clone(),
                }],
            },
            updated_plan: None,
            target_group_id: event.group_id.clone(),
            target_segment_id: event.segment_id.clone(),
            target_participant_device_ids: replacement_device.clone().into_iter().collect(),
            transfer_source_device_id: event.device_id.clone(),
            replica_updates: event
                .device_id
                .clone()
                .into_iter()
                .map(|device_id| DeviceStatusUpdate {
                    device_id,
                    status: "failed".to_string(),
                    last_error: event.reason.clone(),
                })
                .collect(),
            role_group_updates: replacement_device
                .clone()
                .into_iter()
                .map(|device_id| DeviceStatusUpdate {
                    device_id,
                    status: "joining".to_string(),
                    last_error: None,
                })
                .collect(),
            reason: pause_reason,
        })
    }

    fn work_session_locked(
        &self,
        conn: &Connection,
        session_id: &str,
    ) -> Result<Option<PersistedWorkSessionRecord>> {
        conn.query_row(
            "SELECT session_id, job_id, network_id, model_version_id, status, active_segment_id,
                    state_owner_device_id, state_transfer_policy, state_sequence_position,
                    last_error, updated_at
             FROM work_sessions WHERE session_id = ?1",
            [session_id],
            |row| {
                Ok(PersistedWorkSessionRecord {
                    session_id: row.get(0)?,
                    job_id: row.get(1)?,
                    network_id: row.get(2)?,
                    model_version_id: row.get(3)?,
                    status: row.get(4)?,
                    active_segment_id: row.get(5)?,
                    state_owner_device_id: row.get(6)?,
                    state_transfer_policy: row.get(7)?,
                    state_sequence_position: row.get::<_, Option<i64>>(8)?.map(|v| v as u32),
                    last_error: row.get(9)?,
                    updated_at: row.get(10)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    fn work_assignment_locked(
        &self,
        conn: &Connection,
        assignment_id: &str,
    ) -> Result<Option<(WorkAssignmentRecord, shared::RoleAssignment)>> {
        conn.query_row(
            "SELECT assignment_id, job_id, session_id, network_id, device_id, segment_id,
                    workload_kind, role, claim_mode, status, execution_plan_json,
                    active_segment_json, created_at, assigned_at, lease_expires_at
             FROM work_assignments WHERE assignment_id = ?1",
            [assignment_id],
            |row| {
                let record = WorkAssignmentRecord {
                    assignment_id: row.get(0)?,
                    job_id: row.get(1)?,
                    session_id: row.get(2)?,
                    network_id: row.get(3)?,
                    device_id: row.get(4)?,
                    segment_id: row.get(5)?,
                    workload_kind: parse_json_column(row.get(6)?)?,
                    role: parse_json_column(row.get(7)?)?,
                    claim_mode: parse_json_column(row.get(8)?)?,
                    status: row.get(9)?,
                    created_at: row.get(12)?,
                    assigned_at: row.get(13)?,
                    lease_expires_at: row.get(14)?,
                };
                let execution_plan = parse_json_column(row.get(10)?)?;
                let active_segment = parse_json_column(row.get(11)?)?;
                let assignment = shared::RoleAssignment {
                    assignment_id: record.assignment_id.clone(),
                    job_id: record.job_id.clone(),
                    network_id: record.network_id.clone(),
                    device_id: record.device_id.clone(),
                    workload_kind: record.workload_kind,
                    role: record.role,
                    execution_plan,
                    active_segment,
                };
                Ok((record, assignment))
            },
        )
        .optional()
        .map_err(Into::into)
    }

    fn work_lease_locked(
        &self,
        conn: &Connection,
        lease_id: &str,
    ) -> Result<Option<WorkLeaseRecord>> {
        conn.query_row(
            "SELECT lease_id, job_id, session_id, assignment_id, segment_id, network_id,
                    device_id, workload_kind, role, status, lease_target_worker_count,
                    lease_target_batch_size, lease_expires_at, updated_at
             FROM work_leases WHERE lease_id = ?1",
            [lease_id],
            |row| {
                Ok(WorkLeaseRecord {
                    lease_id: row.get(0)?,
                    job_id: row.get(1)?,
                    session_id: row.get(2)?,
                    assignment_id: row.get(3)?,
                    segment_id: row.get(4)?,
                    network_id: row.get(5)?,
                    device_id: row.get(6)?,
                    workload_kind: parse_json_column(row.get(7)?)?,
                    role: parse_json_column(row.get(8)?)?,
                    status: row.get(9)?,
                    lease_target_worker_count: row
                        .get::<_, Option<i64>>(10)?
                        .map(|value| value as u32),
                    lease_target_batch_size: row
                        .get::<_, Option<i64>>(11)?
                        .map(|value| value as u32),
                    lease_expires_at: row.get(12)?,
                    updated_at: row.get(13)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    fn training_job_locked(
        &self,
        conn: &Connection,
        assignment_id: &str,
        lease_id: &str,
    ) -> Result<TrainingJob> {
        conn.query_row(
            "SELECT job_id, network_id, workload_kind, runtime_family, runtime_mode,
                    ownership_mode, trainer_backend, status, model_version_id,
                    adapter_version_id, dataset_shard_ids_json, replay_trace_ids_json,
                    required_roles_json, target_global_batch_size, target_micro_batch_size,
                    gradient_accumulation_steps, max_steps, max_samples, created_at, updated_at
             FROM training_jobs
             WHERE job_id = (
                SELECT job_id FROM work_assignments WHERE assignment_id = ?1
             )
             AND job_id = (
                SELECT job_id FROM work_leases WHERE lease_id = ?2
             )",
            params![assignment_id, lease_id],
            |row| {
                Ok(TrainingJob {
                    job_id: row.get(0)?,
                    network_id: row.get(1)?,
                    workload_kind: parse_json_column(row.get(2)?)?,
                    runtime_family: parse_json_column(row.get(3)?)?,
                    runtime_mode: parse_json_column(row.get(4)?)?,
                    ownership_mode: parse_json_column(row.get(5)?)?,
                    trainer_backend: parse_json_column(row.get(6)?)?,
                    status: row.get(7)?,
                    model_version_id: row.get(8)?,
                    adapter_version_id: row.get(9)?,
                    dataset_shard_ids: parse_json_column(row.get(10)?)?,
                    replay_trace_ids: parse_json_column(row.get(11)?)?,
                    required_roles: parse_json_column(row.get(12)?)?,
                    target_global_batch_size: row.get::<_, i64>(13)? as u32,
                    target_micro_batch_size: row.get::<_, i64>(14)? as u32,
                    gradient_accumulation_steps: row.get::<_, i64>(15)? as u32,
                    max_steps: row.get::<_, Option<i64>>(16)?.map(|value| value as u64),
                    max_samples: row.get::<_, Option<i64>>(17)?.map(|value| value as u64),
                    created_at: row.get(18)?,
                    updated_at: row.get(19)?,
                })
            },
        )
        .optional()?
        .ok_or_else(|| {
            ControlPlaneError::not_found(
                "training_job_missing_for_assignment",
                format!(
                    "no training job found for assignment {} and lease {}",
                    assignment_id, lease_id
                ),
            )
        })
    }

    fn latest_work_session_for_job_locked(
        &self,
        conn: &Connection,
        job_id: &str,
    ) -> Result<Option<PersistedWorkSessionRecord>> {
        conn.query_row(
            "SELECT session_id, job_id, network_id, model_version_id, status, active_segment_id,
                    state_owner_device_id, state_transfer_policy, state_sequence_position,
                    last_error, updated_at
             FROM work_sessions
             WHERE job_id = ?1
             ORDER BY updated_at DESC, session_id DESC
             LIMIT 1",
            [job_id],
            |row| {
                Ok(PersistedWorkSessionRecord {
                    session_id: row.get(0)?,
                    job_id: row.get(1)?,
                    network_id: row.get(2)?,
                    model_version_id: row.get(3)?,
                    status: row.get(4)?,
                    active_segment_id: row.get(5)?,
                    state_owner_device_id: row.get(6)?,
                    state_transfer_policy: row.get(7)?,
                    state_sequence_position: row
                        .get::<_, Option<i64>>(8)?
                        .map(|value| value as u32),
                    last_error: row.get(9)?,
                    updated_at: row.get(10)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    fn latest_rollout_engine_status_for_session_locked(
        &self,
        conn: &Connection,
        session_id: &str,
    ) -> Result<Option<RolloutEngineStatus>> {
        conn.query_row(
            "SELECT engine_id, backend, backend_version, active_weight_version_label,
                    bound_tokenizer_id, active_routing_artifact_id, determinism_mode,
                    paused_request_count, resumed_request_count, active_batch_count,
                    pending_prompt_count, draining, refit_in_progress, refit_method,
                    refit_propagation_lag_ms, memory_regions_json
             FROM rollout_engine_status_snapshots
             WHERE session_id = ?1
             ORDER BY updated_at DESC, engine_id ASC
             LIMIT 1",
            [session_id],
            |row| {
                Ok(RolloutEngineStatus {
                    engine_id: row.get(0)?,
                    backend: row.get(1)?,
                    backend_version: row.get(2)?,
                    active_weight_version_label: row.get(3)?,
                    bound_tokenizer_id: row.get(4)?,
                    active_routing_artifact_id: row.get(5)?,
                    determinism_mode: parse_json_column(row.get(6)?)?,
                    paused_request_count: row.get::<_, i64>(7)? as u32,
                    resumed_request_count: row.get::<_, i64>(8)? as u32,
                    active_batch_count: row.get::<_, i64>(9)? as u32,
                    pending_prompt_count: row.get::<_, i64>(10)? as u32,
                    draining: row.get(11)?,
                    refit_in_progress: row.get(12)?,
                    refit_method: parse_json_column_opt(row.get(13)?)?,
                    refit_propagation_lag_ms: row
                        .get::<_, Option<i64>>(14)?
                        .map(|value| value as u64),
                    memory_regions: parse_json_column(row.get(15)?)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    fn role_group_statuses_locked(
        &self,
        conn: &Connection,
        network_id: &str,
    ) -> Result<Vec<RoleGroupStatus>> {
        let mut stmt = conn.prepare(
            "SELECT group_id, session_id, job_id, model_version_id, workload_kind, role,
                    execution_island_id, compatibility_class, backend_contract_hash,
                    fast_path_eligible, island_class, transport_tier, engine_id, backend,
                    backend_version, active_weight_version_label, bound_tokenizer_id,
                    active_routing_artifact_id, determinism_mode, paused_request_count,
                    resumed_request_count, active_batch_count, pending_prompt_count,
                    draining, refit_in_progress, refit_method, refit_propagation_lag_ms,
                    memory_regions_json
             FROM rollout_engine_status_snapshots
             WHERE network_id = ?1
             ORDER BY updated_at DESC, engine_id ASC",
        )?;
        let rows = stmt.query_map([network_id], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                parse_json_column::<WorkloadKind>(row.get(4)?)?,
                parse_json_column::<RoleKind>(row.get(5)?)?,
                row.get::<_, String>(6)?,
                parse_json_column(row.get(7)?)?,
                row.get::<_, Option<String>>(8)?,
                row.get::<_, bool>(9)?,
                parse_json_column(row.get(10)?)?,
                parse_json_column(row.get(11)?)?,
                row.get::<_, String>(12)?,
                row.get::<_, String>(13)?,
                row.get::<_, String>(14)?,
                row.get::<_, Option<String>>(15)?,
                row.get::<_, Option<String>>(16)?,
                row.get::<_, Option<String>>(17)?,
                parse_json_column(row.get(18)?)?,
                row.get::<_, i64>(19)? as u32,
                row.get::<_, i64>(20)? as u32,
                row.get::<_, i64>(21)? as u32,
                row.get::<_, i64>(22)? as u32,
                row.get::<_, bool>(23)?,
                row.get::<_, bool>(24)?,
                parse_json_column_opt(row.get(25)?)?,
                row.get::<_, Option<i64>>(26)?.map(|value| value as u64),
                parse_json_column(row.get(27)?)?,
            ))
        })?;

        let mut grouped = BTreeMap::<String, RoleGroupStatus>::new();
        for row in rows {
            let (
                group_id,
                session_id,
                job_id,
                model_version_id,
                workload_kind,
                role,
                execution_island_id,
                compatibility_class,
                backend_contract_hash,
                fast_path_eligible,
                island_class,
                transport_tier,
                engine_id,
                backend,
                backend_version,
                active_weight_version_label,
                bound_tokenizer_id,
                active_routing_artifact_id,
                determinism_mode,
                paused_request_count,
                resumed_request_count,
                active_batch_count,
                pending_prompt_count,
                draining,
                refit_in_progress,
                refit_method,
                refit_propagation_lag_ms,
                memory_regions,
            ) = row?;

            if let Some(status) = grouped.get_mut(&group_id) {
                status.member_count += 1;
                continue;
            }

            grouped.insert(
                group_id.clone(),
                RoleGroupStatus {
                    group_id,
                    session_id,
                    job_id,
                    network_id: network_id.to_string(),
                    model_version_id,
                    workload_kind,
                    role,
                    execution_island_id,
                    compatibility_class,
                    backend_contract_hash,
                    fast_path_eligible,
                    island_class,
                    transport_tier,
                    member_count: 1,
                    lease: None,
                    workload: None,
                    members: Vec::new(),
                    role_telemetry: None,
                    provider_telemetry: None,
                    rollout_engine: Some(RolloutEngineStatus {
                        engine_id,
                        backend,
                        backend_version,
                        active_weight_version_label,
                        bound_tokenizer_id,
                        active_routing_artifact_id,
                        determinism_mode,
                        paused_request_count,
                        resumed_request_count,
                        active_batch_count,
                        pending_prompt_count,
                        draining,
                        refit_in_progress,
                        refit_method,
                        refit_propagation_lag_ms,
                        memory_regions,
                    }),
                },
            );
        }

        Ok(grouped.into_values().collect())
    }

    fn build_work_session_status_locked(
        &self,
        conn: &Connection,
        record: &PersistedWorkSessionRecord,
    ) -> Result<WorkSessionStatus> {
        let checkpoint = self.latest_checkpoint_for_session_locked(conn, &record.session_id)?;
        Ok(WorkSessionStatus {
            session_id: record.session_id.clone(),
            status: record.status.clone(),
            active_segment_id: record.active_segment_id.clone(),
            state_owner_device_id: record.state_owner_device_id.clone(),
            state_transfer_policy: parse_state_transfer_policy(&record.state_transfer_policy)?,
            state_sequence_position: record.state_sequence_position,
            latest_batch_size: None,
            latest_active_work_items: None,
            latest_deferred_work_items: None,
            lease_work_ids: Vec::new(),
            lease_target_worker_count: None,
            lease_target_batch_size: None,
            cohort_key: None,
            cohort_total_items: None,
            cohort_ready_items: None,
            cohort_blocked_items: None,
            cohort_leased_items: None,
            cohort_active_items: None,
            state_checkpoint_device_id: checkpoint
                .as_ref()
                .map(|value| value.custody_device_id.clone()),
            state_checkpoint_created_at: checkpoint.as_ref().map(|value| value.created_at.clone()),
            updated_at: record.updated_at.clone(),
            last_error: record.last_error.clone(),
            checkpoint: None,
            replicas: Vec::new(),
            recent_batches: Vec::new(),
            role_telemetry: None,
            rollout_engine: self
                .latest_rollout_engine_status_for_session_locked(conn, &record.session_id)?,
            observability_events: Vec::new(),
        })
    }

    fn latest_checkpoint_for_session_locked(
        &self,
        conn: &Connection,
        session_id: &str,
    ) -> Result<Option<CheckpointContext>> {
        conn.query_row(
            "SELECT checkpoint_id, custody_device_id, created_at
             FROM checkpoints WHERE session_id = ?1
             ORDER BY COALESCE(state_sequence_position, 0) DESC, created_at DESC
             LIMIT 1",
            [session_id],
            |row| {
                Ok(CheckpointContext {
                    checkpoint_id: row.get(0)?,
                    custody_device_id: row.get(1)?,
                    created_at: row.get(2)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    fn replacement_device_for_role_locked(
        &self,
        conn: &Connection,
        network_id: &str,
        role: RoleKind,
        exclude_device_id: Option<&str>,
    ) -> Result<Option<String>> {
        let mut stmt = conn.prepare(
            "SELECT device_id, status, supported_roles_json
             FROM devices WHERE network_id = ?1 ORDER BY last_seen_at DESC",
        )?;
        let rows = stmt.query_map([network_id], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                parse_json_column::<Vec<RoleKind>>(row.get(2)?)?,
            ))
        })?;
        for row in rows {
            let (device_id, status, roles) = row?;
            if exclude_device_id == Some(device_id.as_str()) {
                continue;
            }
            if roles.contains(&role) && matches!(status.as_str(), "ready" | "online") {
                return Ok(Some(device_id));
            }
        }
        Ok(None)
    }

    fn recovery_attempt_count_locked(
        &self,
        conn: &Connection,
        session_id: &str,
        role: RoleKind,
    ) -> Result<u32> {
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM recovery_events WHERE session_id = ?1 AND role = ?2",
            params![session_id, serde_json::to_string(&role)?],
            |row| row.get(0),
        )?;
        Ok(count as u32)
    }

    fn record_control_plane_event_locked(
        &self,
        conn: &Connection,
        event: EventSeed<'_>,
    ) -> Result<()> {
        conn.execute(
            "INSERT INTO control_plane_events (
                network_id, job_id, session_id, device_id, role, event_kind, detail, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                event.network_id,
                event.job_id,
                event.session_id,
                event.device_id,
                event
                    .role
                    .map(|value| serde_json::to_string(&value))
                    .transpose()?,
                event.event_kind,
                event.detail,
                now()?,
            ],
        )?;
        Ok(())
    }

    fn record_sensitive_action_audit_locked(
        &self,
        conn: &Connection,
        audit: SensitiveActionAuditEventRecord,
    ) -> Result<()> {
        conn.execute(
            "INSERT INTO sensitive_action_audit_events (
                audit_id, network_id, action, status, principal_device_id, principal_user_id,
                resource_kind, resource_id, policy_ids_json, occurred_at, detail
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                audit.audit_id,
                audit.network_id,
                audit.action,
                audit.status,
                audit.principal_device_id,
                audit.principal_user_id,
                audit.resource_kind,
                audit.resource_id,
                serde_json::to_string(&audit.policy_ids)?,
                audit.occurred_at,
                audit.detail,
            ],
        )?;
        Ok(())
    }

    fn worker_trust_profile_locked(
        &self,
        conn: &Connection,
        device_id: &str,
    ) -> Result<Option<WorkerTrustRecord>> {
        conn.query_row(
            "SELECT device_id, network_id, pool_id, trust_tier, attestation_mode,
                    allow_public_peering, allow_untrusted_artifact_write, allowed_roles_json,
                    allowed_workloads_json, verified_at, expires_at
             FROM worker_trust_profiles
             WHERE device_id = ?1",
            [device_id],
            |row| {
                Ok(WorkerTrustRecord {
                    device_id: row.get(0)?,
                    network_id: row.get(1)?,
                    pool_id: row.get(2)?,
                    trust_tier: row.get(3)?,
                    attestation_mode: row.get(4)?,
                    allow_public_peering: row.get(5)?,
                    allow_untrusted_artifact_write: row.get(6)?,
                    allowed_roles: parse_json_column(row.get(7)?)?,
                    allowed_workloads: parse_json_column(row.get(8)?)?,
                    verified_at: row.get(9)?,
                    expires_at: row.get(10)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    fn role_permission_policies_locked(
        &self,
        conn: &Connection,
        network_id: &str,
        role: &RoleKind,
    ) -> Result<Vec<RolePermissionPolicyRecord>> {
        let mut stmt = conn.prepare(
            "SELECT rule_id, network_id, role, allowed_capabilities_json, required_trust_tier,
                    allowed_workloads_json, allow_cross_pool_claims, updated_at
             FROM role_permission_policies
             WHERE network_id = ?1 AND role = ?2
             ORDER BY updated_at ASC",
        )?;
        let rows = stmt.query_map(params![network_id, enum_label(role)?], |row| {
            Ok(RolePermissionPolicyRecord {
                rule_id: row.get(0)?,
                network_id: row.get(1)?,
                role: row.get(2)?,
                allowed_capabilities: parse_json_column(row.get(3)?)?,
                required_trust_tier: row.get(4)?,
                allowed_workloads: parse_json_column(row.get(5)?)?,
                allow_cross_pool_claims: row.get(6)?,
                updated_at: row.get(7)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn artifact_access_policies_locked(
        &self,
        conn: &Connection,
        network_id: &str,
        resource_kind: &SecuredResourceKind,
        resource_id: &str,
    ) -> Result<Vec<ArtifactAccessPolicyRecord>> {
        let mut stmt = conn.prepare(
            "SELECT policy_id, network_id, resource_kind, resource_id, access_mode,
                    allowed_roles_json, allowed_device_ids_json, allowed_job_ids_json,
                    require_same_network, require_trusted_worker, updated_at
             FROM artifact_access_policies
             WHERE network_id = ?1 AND resource_kind = ?2 AND resource_id = ?3
             ORDER BY updated_at ASC",
        )?;
        let rows = stmt.query_map(
            params![network_id, enum_label(resource_kind)?, resource_id],
            |row| {
                Ok(ArtifactAccessPolicyRecord {
                    policy_id: row.get(0)?,
                    network_id: row.get(1)?,
                    resource_kind: row.get(2)?,
                    resource_id: row.get(3)?,
                    access_mode: row.get(4)?,
                    allowed_roles: parse_json_column(row.get(5)?)?,
                    allowed_device_ids: parse_json_column(row.get(6)?)?,
                    allowed_job_ids: parse_json_column(row.get(7)?)?,
                    require_same_network: row.get(8)?,
                    require_trusted_worker: row.get(9)?,
                    updated_at: row.get(10)?,
                })
            },
        )?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn peer_connectivity_policies_locked(
        &self,
        conn: &Connection,
        network_id: &str,
        source_device_id: &str,
        target_device_id: &str,
    ) -> Result<Vec<PeerConnectivityPolicyRecord>> {
        let mut stmt = conn.prepare(
            "SELECT policy_id, network_id, source_device_id, target_device_id,
                    direction, disposition, reason, updated_at
             FROM peer_connectivity_policies
             WHERE network_id = ?1
               AND ((source_device_id = ?2 AND target_device_id = ?3)
                 OR (source_device_id = ?3 AND target_device_id = ?2))
             ORDER BY updated_at ASC",
        )?;
        let rows = stmt.query_map(
            params![network_id, source_device_id, target_device_id],
            |row| {
                Ok(PeerConnectivityPolicyRecord {
                    policy_id: row.get(0)?,
                    network_id: row.get(1)?,
                    source_device_id: row.get(2)?,
                    target_device_id: row.get(3)?,
                    direction: row.get(4)?,
                    disposition: row.get(5)?,
                    reason: row.get(6)?,
                    updated_at: row.get(7)?,
                })
            },
        )?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn security_audit_events_locked(
        &self,
        conn: &Connection,
        network_id: &str,
    ) -> Result<Vec<SensitiveActionAuditEventRecord>> {
        let mut stmt = conn.prepare(
            "SELECT audit_id, network_id, action, status, principal_device_id, principal_user_id,
                    resource_kind, resource_id, policy_ids_json, occurred_at, detail
             FROM sensitive_action_audit_events
             WHERE network_id = ?1
             ORDER BY occurred_at ASC, audit_id ASC",
        )?;
        let rows = stmt.query_map([network_id], |row| {
            Ok(SensitiveActionAuditEventRecord {
                audit_id: row.get(0)?,
                network_id: row.get(1)?,
                action: row.get(2)?,
                status: row.get(3)?,
                principal_device_id: row.get(4)?,
                principal_user_id: row.get(5)?,
                resource_kind: row.get(6)?,
                resource_id: row.get(7)?,
                policy_ids: parse_json_column(row.get(8)?)?,
                occurred_at: row.get(9)?,
                detail: row.get(10)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn audit_submit_denial_locked(
        &self,
        conn: &Connection,
        request: &SubmitWorkRequest,
        detail: String,
        denied_reason: AuthorizationDeniedReason,
        policy_ids: Vec<String>,
    ) -> Result<()> {
        self.record_sensitive_action_audit_locked(
            conn,
            SensitiveActionAuditEventRecord {
                audit_id: format!("audit-deny-submit-{}", request.request_id),
                network_id: request.network_id.clone(),
                action: "claim_role".to_string(),
                status: "denied".to_string(),
                principal_device_id: Some(request.device_id.clone()),
                principal_user_id: None,
                resource_kind: None,
                resource_id: Some(request.request_id.clone()),
                policy_ids,
                occurred_at: now()?,
                detail: Some(format!("{detail} ({denied_reason:?})")),
            },
        )
    }

    fn authorize_security_request(
        &self,
        request: &AuthorizationRequest,
        action: SensitiveActionKind,
        resource_kind: SecuredResourceKind,
        resource_id: &str,
        requested_access_mode: ArtifactAccessMode,
    ) -> Result<AuthorizationDecision> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        self.authorize_security_request_locked(
            &conn,
            request,
            action,
            resource_kind,
            resource_id,
            requested_access_mode,
        )
    }

    fn authorize_security_request_locked(
        &self,
        conn: &Connection,
        request: &AuthorizationRequest,
        action: SensitiveActionKind,
        resource_kind: SecuredResourceKind,
        resource_id: &str,
        requested_access_mode: ArtifactAccessMode,
    ) -> Result<AuthorizationDecision> {
        let principal_device_id = request.principal_device_id.clone().ok_or_else(|| {
            ControlPlaneError::rejected(
                "principal_device_required",
                "security authorization requires a principal device",
            )
        })?;
        let role = request.role.ok_or_else(|| {
            ControlPlaneError::rejected(
                "role_required",
                "security authorization requires an active role",
            )
        })?;
        let trust = self
            .worker_trust_profile_locked(conn, &principal_device_id)?
            .ok_or_else(|| {
                ControlPlaneError::rejected(
                    "worker_trust_missing",
                    format!(
                        "device {} is missing an active worker trust profile",
                        principal_device_id
                    ),
                )
            })?;
        if trust.network_id != request.network_id {
            self.audit_security_denial_locked(
                conn,
                request,
                action,
                resource_kind,
                resource_id,
                AuthorizationDeniedReason::NetworkMismatch,
                Vec::new(),
                "worker trust profile targets another network".to_string(),
            )?;
            return Err(ControlPlaneError::rejected(
                "worker_trust_network_mismatch",
                format!(
                    "device {} trust profile does not apply to network {}",
                    principal_device_id, request.network_id
                ),
            ));
        }

        let capability = capability_for_action(action);
        let role_label = enum_label(role)?;
        if !trust
            .allowed_roles
            .iter()
            .any(|allowed| allowed == &role_label)
        {
            self.audit_security_denial_locked(
                conn,
                request,
                action,
                resource_kind,
                resource_id,
                AuthorizationDeniedReason::RoleNotPermitted,
                vec![format!("trust:{}", principal_device_id)],
                format!(
                    "role {:?} is not permitted for this worker trust profile",
                    role
                ),
            )?;
            return Err(ControlPlaneError::rejected(
                "role_not_permitted",
                format!(
                    "device {} is not trusted for role {:?}",
                    principal_device_id, role
                ),
            ));
        }

        let rules = self.role_permission_policies_locked(conn, &request.network_id, &role)?;
        let matched_rule = rules.iter().find(|rule| {
            rule.allowed_capabilities
                .iter()
                .any(|allowed| allowed == &enum_label(capability).unwrap())
                && trust_tier_allows(&trust.trust_tier, &rule.required_trust_tier)
                && match request.workload_kind {
                    Some(workload_kind) => rule
                        .allowed_workloads
                        .iter()
                        .any(|allowed| allowed == &enum_label(workload_kind).unwrap()),
                    None => true,
                }
        });
        let Some(rule) = matched_rule else {
            self.audit_security_denial_locked(
                conn,
                request,
                action,
                resource_kind,
                resource_id,
                AuthorizationDeniedReason::CapabilityMissing,
                rules.iter().map(|rule| rule.rule_id.clone()).collect(),
                format!(
                    "device {} lacks {:?} capability or sufficient trust tier for role {:?}",
                    principal_device_id, capability, role
                ),
            )?;
            return Err(ControlPlaneError::rejected(
                "security_capability_denied",
                format!(
                    "device {} is not authorized for {:?} as role {:?}",
                    principal_device_id, action, role
                ),
            ));
        };

        let mut policy_ids = vec![rule.rule_id.clone()];
        match action {
            SensitiveActionKind::ReadArtifact
            | SensitiveActionKind::ReadDatasetShard
            | SensitiveActionKind::ReadReplayTrace
            | SensitiveActionKind::InterruptRollout
            | SensitiveActionKind::ApplyWeightRefit => {
                let policies = self.artifact_access_policies_locked(
                    conn,
                    &request.network_id,
                    &resource_kind,
                    resource_id,
                )?;
                let matched_policy = policies.iter().find(|policy| {
                    access_mode_allows(&policy.access_mode, requested_access_mode)
                        && (!policy.require_same_network || policy.network_id == trust.network_id)
                        && (!policy.require_trusted_worker
                            || trust.network_id == request.network_id)
                        && (policy.allowed_roles.is_empty()
                            || policy
                                .allowed_roles
                                .iter()
                                .any(|allowed| allowed == &role_label))
                        && (policy.allowed_device_ids.is_empty()
                            || policy
                                .allowed_device_ids
                                .iter()
                                .any(|allowed| allowed == &principal_device_id))
                        && policy.allowed_job_ids.is_empty()
                });
                let Some(policy) = matched_policy else {
                    let denied_reason = match action {
                        SensitiveActionKind::ReadArtifact => {
                            AuthorizationDeniedReason::ArtifactAccessDenied
                        }
                        SensitiveActionKind::ReadDatasetShard => {
                            AuthorizationDeniedReason::DatasetAccessDenied
                        }
                        SensitiveActionKind::ReadReplayTrace => {
                            AuthorizationDeniedReason::ReplayAccessDenied
                        }
                        SensitiveActionKind::InterruptRollout => {
                            AuthorizationDeniedReason::RolloutControlDenied
                        }
                        SensitiveActionKind::ApplyWeightRefit => {
                            AuthorizationDeniedReason::UpdateGroupAccessDenied
                        }
                        _ => unreachable!(),
                    };
                    self.audit_security_denial_locked(
                        conn,
                        request,
                        action,
                        resource_kind,
                        resource_id,
                        denied_reason,
                        policies
                            .iter()
                            .map(|policy| policy.policy_id.clone())
                            .collect(),
                        format!(
                            "resource {} is not readable by device {} with role {:?}",
                            resource_id, principal_device_id, role
                        ),
                    )?;
                    return Err(ControlPlaneError::rejected(
                        "resource_access_denied",
                        format!(
                            "device {} is not authorized to read {}",
                            principal_device_id, resource_id
                        ),
                    ));
                };
                policy_ids.push(policy.policy_id.clone());
            }
            SensitiveActionKind::ConnectPeer => {
                let target_device_id = request.target_device_id.clone().ok_or_else(|| {
                    ControlPlaneError::rejected(
                        "target_device_required",
                        "peer connectivity decisions require a target device",
                    )
                })?;
                let policies = self.peer_connectivity_policies_locked(
                    conn,
                    &request.network_id,
                    &principal_device_id,
                    &target_device_id,
                )?;
                if let Some(policy) = policies.iter().find(|policy| {
                    policy.disposition == "block"
                        && policy.source_device_id == principal_device_id
                        && policy.target_device_id == target_device_id
                }) {
                    self.audit_security_denial_locked(
                        conn,
                        request,
                        action,
                        resource_kind,
                        resource_id,
                        AuthorizationDeniedReason::PeerBlocked,
                        vec![rule.rule_id.clone(), policy.policy_id.clone()],
                        policy.reason.clone(),
                    )?;
                    return Err(ControlPlaneError::rejected(
                        "peer_blocked",
                        format!(
                            "peer connectivity from {} to {} is blocked",
                            principal_device_id, target_device_id
                        ),
                    ));
                }
                let Some(policy) = policies.iter().find(|policy| {
                    policy.disposition == "allow"
                        && policy.source_device_id == principal_device_id
                        && policy.target_device_id == target_device_id
                }) else {
                    self.audit_security_denial_locked(
                        conn,
                        request,
                        action,
                        resource_kind,
                        resource_id,
                        AuthorizationDeniedReason::PeerBlocked,
                        vec![rule.rule_id.clone()],
                        format!(
                            "peer connectivity from {} to {} has no live allow policy",
                            principal_device_id, target_device_id
                        ),
                    )?;
                    return Err(ControlPlaneError::rejected(
                        "peer_allow_policy_missing",
                        format!(
                            "peer connectivity from {} to {} is not authorized",
                            principal_device_id, target_device_id
                        ),
                    ));
                };
                policy_ids.push(policy.policy_id.clone());
            }
            SensitiveActionKind::ClaimRole
            | SensitiveActionKind::WriteArtifact
            | SensitiveActionKind::PublishPolicy => {}
        }

        self.record_sensitive_action_audit_locked(
            conn,
            SensitiveActionAuditEventRecord {
                audit_id: format!("audit-allow-{}-{:?}", request.request_id, action),
                network_id: request.network_id.clone(),
                action: enum_label(action)?,
                status: enum_label(AuthorizationStatus::Allowed)?,
                principal_device_id: Some(principal_device_id),
                principal_user_id: request.principal_user_id.clone(),
                resource_kind: Some(enum_label(resource_kind)?),
                resource_id: Some(resource_id.to_string()),
                policy_ids: policy_ids.clone(),
                occurred_at: now()?,
                detail: Some(format!(
                    "{:?} authorized for resource {}",
                    action, resource_id
                )),
            },
        )?;

        Ok(AuthorizationDecision {
            request_id: request.request_id.clone(),
            status: AuthorizationStatus::Allowed,
            denied_reason: None,
            policy_ids,
            audit_required: true,
            expires_at: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn audit_security_denial_locked(
        &self,
        conn: &Connection,
        request: &AuthorizationRequest,
        action: SensitiveActionKind,
        resource_kind: SecuredResourceKind,
        resource_id: &str,
        denied_reason: AuthorizationDeniedReason,
        policy_ids: Vec<String>,
        detail: String,
    ) -> Result<()> {
        self.record_sensitive_action_audit_locked(
            conn,
            SensitiveActionAuditEventRecord {
                audit_id: format!("audit-deny-{}-{:?}", request.request_id, action),
                network_id: request.network_id.clone(),
                action: enum_label(action)?,
                status: enum_label(AuthorizationStatus::Denied)?,
                principal_device_id: request.principal_device_id.clone(),
                principal_user_id: request.principal_user_id.clone(),
                resource_kind: Some(enum_label(resource_kind)?),
                resource_id: Some(resource_id.to_string()),
                policy_ids,
                occurred_at: now()?,
                detail: Some(format!("{detail} ({denied_reason:?})")),
            },
        )
    }

    fn requeue_dataset_shards_for_worker_loss(
        &self,
        network_id: &str,
        job_id: &str,
        session_id: &str,
        device_id: &str,
        observed_at: &str,
    ) -> Result<u32> {
        let conn = self.conn.lock().expect("control plane mutex poisoned");
        let leases =
            self.dataset_shard_leases_for_session_device_locked(&conn, session_id, device_id)?;
        let mut requeued = 0_u32;

        for mut lease in leases {
            if !matches!(
                lease.state,
                DataLeaseState::Active | DataLeaseState::Released
            ) {
                continue;
            }

            lease.state = DataLeaseState::Requeued;
            lease.requeue_reason = Some(DataRequeueReason::WorkerLost);
            lease.requeue_count += 1;
            lease.updated_at = observed_at.to_string();

            conn.execute(
                "UPDATE dataset_shard_leases
                 SET state = ?1, requeue_reason = ?2, requeue_count = ?3, updated_at = ?4
                 WHERE lease_id = ?5",
                params![
                    serde_json::to_string(&lease.state)?,
                    lease.requeue_reason.map(enum_json).transpose()?,
                    lease.requeue_count as i64,
                    lease.updated_at,
                    lease.lease_id,
                ],
            )?;

            if let Some(cursor_id) = lease.cursor_id.as_deref() {
                conn.execute(
                    "UPDATE dataset_progress_cursors
                     SET state = ?1, updated_at = ?2
                     WHERE cursor_id = ?3
                       AND session_id = ?4
                       AND assignment_id = ?5
                       AND owner_device_id = ?6",
                    params![
                        serde_json::to_string(&DatasetShardState::Requeued)?,
                        observed_at,
                        cursor_id,
                        session_id,
                        lease.assignment_id,
                        device_id,
                    ],
                )?;
            }

            requeued += 1;
        }

        if requeued > 0 {
            self.record_control_plane_event_locked(
                &conn,
                EventSeed {
                    network_id,
                    job_id: Some(job_id),
                    session_id: Some(session_id),
                    device_id: Some(device_id),
                    role: None,
                    event_kind: "dataset_shards_requeued_after_role_loss",
                    detail: "dataset lease ownership was durably requeued for lost worker",
                },
            )?;
        }

        Ok(requeued)
    }

    fn dataset_shard_leases_for_session_device_locked(
        &self,
        conn: &Connection,
        session_id: &str,
        device_id: &str,
    ) -> Result<Vec<DatasetShardLeaseRecord>> {
        let mut stmt = conn.prepare(
            "SELECT lease_id, dataset_shard_id, job_id, session_id, assignment_id,
                    owner_device_id, owner_role, state, lease_epoch, cursor_id,
                    lease_expires_at, last_heartbeat_at, requeue_reason, requeue_count, updated_at
             FROM dataset_shard_leases
             WHERE session_id = ?1 AND owner_device_id = ?2
             ORDER BY updated_at ASC",
        )?;
        let rows = stmt.query_map(params![session_id, device_id], |row| {
            Ok(DatasetShardLeaseRecord {
                lease_id: row.get(0)?,
                dataset_shard_id: row.get(1)?,
                job_id: row.get(2)?,
                session_id: row.get(3)?,
                assignment_id: row.get(4)?,
                owner_device_id: row.get(5)?,
                owner_role: parse_json_column(row.get(6)?)?,
                state: parse_json_column(row.get(7)?)?,
                lease_epoch: row.get::<_, i64>(8)? as u32,
                cursor_id: row.get(9)?,
                lease_expires_at: row.get(10)?,
                last_heartbeat_at: row.get(11)?,
                requeue_reason: parse_json_column_opt(row.get(12)?)?,
                requeue_count: row.get::<_, i64>(13)? as u32,
                updated_at: row.get(14)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn device_role_inventory_locked(
        &self,
        conn: &Connection,
        network_id: &str,
    ) -> Result<Vec<DeviceRoleInventory>> {
        let mut stmt = conn.prepare(
            "SELECT device_id, status, supported_roles_json
             FROM devices WHERE network_id = ?1",
        )?;
        let rows = stmt.query_map([network_id], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                parse_json_column::<Vec<RoleKind>>(row.get(2)?)?,
            ))
        })?;

        let mut inventory = Vec::new();
        for row in rows {
            let (device_id, status, roles) = row?;
            inventory.push(DeviceRoleInventory {
                status,
                roles,
                trust: self.worker_trust_profile_locked(conn, &device_id)?,
            });
        }
        Ok(inventory)
    }

    fn replay_traces_for_job_locked(
        &self,
        conn: &Connection,
        job_id: &str,
    ) -> Result<Vec<ReplayTrace>> {
        let mut stmt = conn.prepare(
            "SELECT replay_trace_id, job_id, rollout_session_id, actor_model_version_id,
                    reference_model_version_id, reward_model_version_id, verifier_model_version_id,
                    rollout_engine_id, rollout_backend, rollout_backend_version, precision_recipe,
                    determinism_mode, max_logprob_drift_micros, parity_mitigation,
                    routing_provenance_json, routing_artifact_id, sample_count, token_count,
                    storage_uri, content_hash, created_at
             FROM replay_traces WHERE job_id = ?1 ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map([job_id], |row| {
            Ok(ReplayTrace {
                replay_trace_id: row.get(0)?,
                job_id: row.get(1)?,
                rollout_session_id: row.get(2)?,
                actor_model_version_id: row.get(3)?,
                reference_model_version_id: row.get(4)?,
                reward_model_version_id: row.get(5)?,
                verifier_model_version_id: row.get(6)?,
                rollout_engine_id: row.get(7)?,
                rollout_backend: row.get(8)?,
                rollout_backend_version: row.get(9)?,
                precision_recipe: row.get(10)?,
                determinism_mode: parse_json_column(row.get(11)?)?,
                max_logprob_drift_micros: row.get::<_, i64>(12)? as u64,
                parity_mitigation: parse_json_column(row.get(13)?)?,
                routing_provenance: parse_json_column(row.get(14)?)?,
                sample_count: row.get::<_, i64>(16)? as u64,
                token_count: row.get::<_, i64>(17)? as u64,
                storage_uri: row.get(18)?,
                content_hash: row.get(19)?,
                created_at: row.get(20)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn replay_trace_ingestions_for_job_locked(
        &self,
        conn: &Connection,
        job_id: &str,
    ) -> Result<Vec<ReplayTraceIngestionRecord>> {
        let mut stmt = conn.prepare(
            "SELECT ingestion_id, replay_trace_id, job_id, state, integrity_status,
                    sample_count, token_count, actor_model_version_id, reference_model_version_id,
                    reward_model_version_id, content_hash, storage_uri, indexed_at, created_at,
                    updated_at
             FROM replay_trace_ingestions
             WHERE job_id = ?1
             ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map([job_id], |row| {
            Ok(ReplayTraceIngestionRecord {
                ingestion_id: row.get(0)?,
                replay_trace_id: row.get(1)?,
                job_id: row.get(2)?,
                state: parse_json_column(row.get(3)?)?,
                integrity_status: parse_json_column(row.get(4)?)?,
                sample_count: row.get::<_, i64>(5)? as u64,
                token_count: row.get::<_, i64>(6)? as u64,
                actor_model_version_id: row.get(7)?,
                reference_model_version_id: row.get(8)?,
                reward_model_version_id: row.get(9)?,
                content_hash: row.get(10)?,
                storage_uri: row.get(11)?,
                indexed_at: row.get(12)?,
                created_at: row.get(13)?,
                updated_at: row.get(14)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    fn replay_trace_indexes_for_job_locked(
        &self,
        conn: &Connection,
        job_id: &str,
    ) -> Result<Vec<ReplayTraceIndexRecord>> {
        let mut stmt = conn.prepare(
            "SELECT index_id, replay_trace_id, job_id, state, integrity_status,
                    actor_model_version_id, reference_model_version_id, reward_model_version_id,
                    sample_count, token_count, content_hash, dedup_key, created_at
             FROM replay_trace_indexes
             WHERE job_id = ?1
             ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map([job_id], |row| {
            Ok(ReplayTraceIndexRecord {
                index_id: row.get(0)?,
                replay_trace_id: row.get(1)?,
                job_id: row.get(2)?,
                state: parse_json_column(row.get(3)?)?,
                integrity_status: parse_json_column(row.get(4)?)?,
                actor_model_version_id: row.get(5)?,
                reference_model_version_id: row.get(6)?,
                reward_model_version_id: row.get(7)?,
                sample_count: row.get::<_, i64>(8)? as u64,
                token_count: row.get::<_, i64>(9)? as u64,
                content_hash: row.get(10)?,
                dedup_key: row.get(11)?,
                created_at: row.get(12)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }
}

struct EventSeed<'a> {
    network_id: &'a str,
    job_id: Option<&'a str>,
    session_id: Option<&'a str>,
    device_id: Option<&'a str>,
    role: Option<RoleKind>,
    event_kind: &'a str,
    detail: &'a str,
}

struct DeviceRoleInventory {
    status: String,
    roles: Vec<RoleKind>,
    trust: Option<WorkerTrustRecord>,
}

struct CheckpointContext {
    checkpoint_id: String,
    custody_device_id: String,
    #[allow(dead_code)]
    created_at: String,
}

fn now() -> Result<String> {
    Ok(OffsetDateTime::now_utc().format(&Rfc3339)?)
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut output, "{byte:02x}");
    }
    output
}

fn parse_json_column<T: serde::de::DeserializeOwned>(payload: String) -> rusqlite::Result<T> {
    serde_json::from_str(&payload).map_err(|error| {
        rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(error))
    })
}

fn parse_json_column_opt<T: serde::de::DeserializeOwned>(
    payload: Option<String>,
) -> rusqlite::Result<Option<T>> {
    payload.map(parse_json_column).transpose()
}

fn network_transport_classes_locked(
    conn: &Connection,
    network_id: &str,
) -> Result<std::collections::BTreeSet<TransportTrafficClass>> {
    let transport_policy = conn.query_row(
        "SELECT transport_policy_json FROM networks WHERE network_id = ?1",
        [network_id],
        |row| parse_json_column::<shared::TransportPolicy>(row.get(0)?),
    )?;
    Ok(transport_policy
        .classes
        .into_iter()
        .map(|class| class.traffic_class)
        .collect())
}

fn unique_sorted_strings(values: Vec<String>) -> Vec<String> {
    let mut values = values;
    values.sort();
    values.dedup();
    values
}

fn enum_json<T: serde::Serialize>(value: T) -> serde_json::Result<String> {
    serde_json::to_string(&value)
}

fn enum_label<T: serde::Serialize>(value: T) -> serde_json::Result<String> {
    match serde_json::to_value(value)? {
        serde_json::Value::String(label) => Ok(label),
        other => serde_json::to_string(&other),
    }
}

fn parse_state_transfer_policy(value: &str) -> Result<StateTransferPolicy> {
    match value {
        "co_located" => Ok(StateTransferPolicy::CoLocated),
        "checkpoint_handoff" => Ok(StateTransferPolicy::CheckpointHandoff),
        "live_state_handoff" => Ok(StateTransferPolicy::LiveStateHandoff),
        other => Err(ControlPlaneError::invalid(
            "invalid_state_transfer_policy",
            format!("unsupported state transfer policy {other}"),
        )),
    }
}

fn trust_tier_allows(actual: &str, required: &str) -> bool {
    fn rank(value: &str) -> Option<u8> {
        match value {
            "restricted" => Some(0),
            "standard" => Some(1),
            "privileged" => Some(2),
            _ => None,
        }
    }

    match (rank(actual), rank(required)) {
        (Some(actual), Some(required)) => actual >= required,
        _ => false,
    }
}

fn capability_for_action(action: SensitiveActionKind) -> SecurityCapability {
    match action {
        SensitiveActionKind::ClaimRole => SecurityCapability::ClaimRole,
        SensitiveActionKind::ReadArtifact => SecurityCapability::ReadArtifact,
        SensitiveActionKind::WriteArtifact => SecurityCapability::WriteArtifact,
        SensitiveActionKind::ReadDatasetShard => SecurityCapability::ReadDataset,
        SensitiveActionKind::ReadReplayTrace => SecurityCapability::ReadReplay,
        SensitiveActionKind::PublishPolicy => SecurityCapability::PublishPolicy,
        SensitiveActionKind::ConnectPeer => SecurityCapability::ManagePeers,
        SensitiveActionKind::InterruptRollout => SecurityCapability::ManageRollout,
        SensitiveActionKind::ApplyWeightRefit => SecurityCapability::ManageDistributedUpdates,
    }
}

fn access_mode_allows(policy_mode: &str, requested_mode: ArtifactAccessMode) -> bool {
    matches!(
        (policy_mode, requested_mode),
        ("read", ArtifactAccessMode::Read)
            | ("write", ArtifactAccessMode::Write)
            | ("read_write", ArtifactAccessMode::Read)
            | ("read_write", ArtifactAccessMode::Write)
            | ("admin", _)
    )
}

fn validate_assignment_snapshot(
    assignment: &WorkAssignmentRecord,
    snapshot: &shared::RoleAssignment,
) -> Result<()> {
    if assignment.assignment_id != snapshot.assignment_id {
        return Err(ControlPlaneError::invalid(
            "assignment_snapshot_id_mismatch",
            format!(
                "assignment record {} does not match snapshot {}",
                assignment.assignment_id, snapshot.assignment_id
            ),
        ));
    }
    if assignment.job_id != snapshot.job_id {
        return Err(ControlPlaneError::invalid(
            "assignment_snapshot_job_mismatch",
            format!(
                "assignment record job {} does not match snapshot {}",
                assignment.job_id, snapshot.job_id
            ),
        ));
    }
    if assignment.network_id != snapshot.network_id {
        return Err(ControlPlaneError::invalid(
            "assignment_snapshot_network_mismatch",
            format!(
                "assignment record network {} does not match snapshot {}",
                assignment.network_id, snapshot.network_id
            ),
        ));
    }
    if assignment.device_id != snapshot.device_id {
        return Err(ControlPlaneError::invalid(
            "assignment_snapshot_device_mismatch",
            format!(
                "assignment record device {} does not match snapshot {}",
                assignment.device_id, snapshot.device_id
            ),
        ));
    }
    if assignment.workload_kind != snapshot.workload_kind {
        return Err(ControlPlaneError::invalid(
            "assignment_snapshot_workload_mismatch",
            format!(
                "assignment record workload {:?} does not match snapshot {:?}",
                assignment.workload_kind, snapshot.workload_kind
            ),
        ));
    }
    if assignment.role != snapshot.role {
        return Err(ControlPlaneError::invalid(
            "assignment_snapshot_role_mismatch",
            format!(
                "assignment record role {:?} does not match snapshot {:?}",
                assignment.role, snapshot.role
            ),
        ));
    }
    if assignment.segment_id != snapshot.active_segment.segment_id {
        return Err(ControlPlaneError::invalid(
            "assignment_snapshot_segment_mismatch",
            format!(
                "assignment record segment {} does not match snapshot {}",
                assignment.segment_id, snapshot.active_segment.segment_id
            ),
        ));
    }
    Ok(())
}

fn parse_recovery_state(value: String) -> rusqlite::Result<RecoveryState> {
    match value.as_str() {
        "healthy" => Ok(RecoveryState::Healthy),
        "resume_ready" => Ok(RecoveryState::ResumeReady),
        "paused" => Ok(RecoveryState::Paused),
        "failed" => Ok(RecoveryState::Failed),
        _ => Err(rusqlite::Error::FromSqlConversionFailure(
            0,
            rusqlite::types::Type::Text,
            Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("invalid recovery state {}", value),
            )),
        )),
    }
}

fn recovery_state_from_role_state(role_state: RecoveryRoleState) -> RecoveryState {
    match role_state {
        RecoveryRoleState::Healthy => RecoveryState::Healthy,
        RecoveryRoleState::ResumeReady => RecoveryState::ResumeReady,
        RecoveryRoleState::FailedTerminal => RecoveryState::Failed,
        RecoveryRoleState::CoolingDown
        | RecoveryRoleState::DetectingFailure
        | RecoveryRoleState::Quarantined
        | RecoveryRoleState::ReclaimingStaleWork
        | RecoveryRoleState::AwaitingReplacement
        | RecoveryRoleState::AwaitingLiveState
        | RecoveryRoleState::AwaitingCheckpoint
        | RecoveryRoleState::ReplayingPartialWork => RecoveryState::Paused,
    }
}

fn format_recovery_state(state: RecoveryState) -> &'static str {
    match state {
        RecoveryState::Healthy => "healthy",
        RecoveryState::ResumeReady => "resume_ready",
        RecoveryState::Paused => "paused",
        RecoveryState::Failed => "failed",
    }
}

fn recovery_mode_for(
    role: RoleKind,
    failure_kind: RecoveryFailureKind,
) -> (RecoveryRoleState, ResumeMode) {
    match (role, failure_kind) {
        (RoleKind::Actor, RecoveryFailureKind::HeartbeatLost)
        | (RoleKind::Actor, RecoveryFailureKind::ProcessExit)
        | (RoleKind::Actor, RecoveryFailureKind::LeaseExpired) => (
            RecoveryRoleState::ReplayingPartialWork,
            ResumeMode::RequiresPartialReplay,
        ),
        (RoleKind::Verifier, RecoveryFailureKind::VerifierUnavailable) => (
            RecoveryRoleState::AwaitingReplacement,
            ResumeMode::Immediate,
        ),
        (RoleKind::Environment, RecoveryFailureKind::EnvironmentUnavailable) => {
            (RecoveryRoleState::CoolingDown, ResumeMode::Immediate)
        }
        (RoleKind::Learner, RecoveryFailureKind::RuntimeRestart)
        | (RoleKind::Learner, RecoveryFailureKind::CheckpointWriteFailed)
        | (RoleKind::Learner, RecoveryFailureKind::CheckpointRestoreFailed)
        | (RoleKind::CheckpointStore, RecoveryFailureKind::CheckpointWriteFailed) => (
            RecoveryRoleState::AwaitingCheckpoint,
            ResumeMode::RequiresCheckpointTransfer,
        ),
        (_, RecoveryFailureKind::StateTransferFailed) => (
            RecoveryRoleState::AwaitingLiveState,
            ResumeMode::RequiresLiveStateTransfer,
        ),
        _ => (
            RecoveryRoleState::AwaitingReplacement,
            ResumeMode::Immediate,
        ),
    }
}

fn stale_work_actions_for(
    role: RoleKind,
    failure_kind: RecoveryFailureKind,
) -> Vec<StaleWorkAction> {
    let mut actions = vec![
        StaleWorkAction::ReleaseLease,
        StaleWorkAction::RequeueSegment,
    ];
    match role {
        RoleKind::Actor => actions.push(StaleWorkAction::ReassignReplayShard),
        RoleKind::Learner => actions.push(StaleWorkAction::ResetBatchWindow),
        RoleKind::CheckpointStore => actions.push(StaleWorkAction::MarkCheckpointWriterLost),
        RoleKind::Environment => actions.push(StaleWorkAction::RequeueSegment),
        _ => {}
    }
    if matches!(failure_kind, RecoveryFailureKind::StateTransferFailed) {
        actions.push(StaleWorkAction::InvalidatePendingTransfer);
    }
    actions
}

#[allow(dead_code)]
fn _touch_connectivity_state(_: DeviceConnectivityState, _: WorkSessionStatus) {}
