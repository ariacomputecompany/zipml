use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;
use zipml_shared::{
    authorize_runtime_request, ArtifactCleanupRecord, ArtifactTier, AuthorizationDeniedReason,
    AuthorizationRequest, AuthorizationStatus, FailoverDecision, RegroupStrategy, ResumeMode,
    RoleKind, SecuredResourceKind, SensitiveActionAuditEvent, SensitiveActionKind,
};

use crate::backend::ArtifactBackend;
use crate::types::{
    ActiveFailoverState, ArtifactCleanupRunReport, ArtifactRetentionReport, ArtifactRunReport,
    ArtifactRuntimeError, ArtifactRuntimeInventory, ArtifactRuntimeSeed, RestoreRunReport,
};

pub struct ArtifactRuntime<B> {
    network_id: String,
    security: std::collections::BTreeMap<String, zipml_shared::RuntimeSecuritySnapshot>,
    inventory: ArtifactRuntimeInventory,
    backend: B,
    active_failover: Option<ActiveFailoverState>,
    security_audits: Vec<SensitiveActionAuditEvent>,
}

impl<B: ArtifactBackend> ArtifactRuntime<B> {
    pub fn new(seed: ArtifactRuntimeSeed, backend: B) -> Result<Self, ArtifactRuntimeError> {
        let mut security_audits = Vec::new();
        validate_runtime_security(&seed, &mut security_audits)?;
        Ok(Self {
            network_id: seed.network_id,
            security: seed.security,
            inventory: seed.inventory,
            backend,
            active_failover: None,
            security_audits,
        })
    }

    pub fn execute_transfer_session(
        &mut self,
        transfer_session_id: &str,
    ) -> Result<ArtifactRunReport, ArtifactRuntimeError> {
        let transfer_index = self
            .inventory
            .transfer_sessions
            .iter()
            .position(|session| session.transfer_session_id == transfer_session_id)
            .ok_or_else(|| {
                ArtifactRuntimeError::UnknownTransferSession(transfer_session_id.to_string())
            })?;

        let mut session = self.inventory.transfer_sessions[transfer_index].clone();
        let principal_device_id = self.inventory.manifest.created_by_device_id.clone();
        let resource_id = session
            .checkpoint_id
            .clone()
            .unwrap_or_else(|| self.inventory.manifest.artifact_id.clone());
        self.authorize(
            &principal_device_id,
            RoleKind::CheckpointStore,
            SensitiveActionKind::ReadArtifact,
            Some(SecuredResourceKind::Checkpoint),
            Some(resource_id.clone()),
            None,
        )?;
        self.authorize(
            &principal_device_id,
            RoleKind::CheckpointStore,
            SensitiveActionKind::WriteArtifact,
            Some(SecuredResourceKind::Checkpoint),
            Some(resource_id),
            None,
        )?;
        session.source_tier = session
            .source_tier
            .map(|preferred| resolve_available_source_tier(&self.inventory, preferred))
            .transpose()?;
        let target_tier = session.target_tier;
        let chunks = self.inventory.manifest.chunks.clone();
        let start_index = session.next_chunk_index as usize;
        session.status = "streaming".to_string();
        if session.started_at.is_none() {
            session.started_at = Some(now_rfc3339()?);
        }
        session.last_error = None;

        for chunk in chunks.iter().skip(start_index) {
            let result = self.backend.transfer_chunk(&session, chunk)?;
            if !result.verified {
                session.status = "failed".to_string();
                session.last_error = Some(format!(
                    "integrity verification failed for {}",
                    chunk.chunk_id
                ));
                session.updated_at = now_rfc3339()?;
                self.inventory.transfer_sessions[transfer_index] = session;
                return Err(ArtifactRuntimeError::IntegrityVerificationFailed {
                    chunk_id: chunk.chunk_id.clone(),
                });
            }
            session.bytes_transferred =
                session.bytes_transferred.saturating_add(result.bytes_moved);
            session.next_chunk_index = chunk.chunk_index + 1;
            session.updated_at = now_rfc3339()?;
        }

        session.status = "complete".to_string();
        session.bytes_transferred = session.bytes_total;
        self.inventory.transfer_sessions[transfer_index] = session.clone();

        if let Some(target_tier) = target_tier {
            promote_tier_location(&mut self.inventory, target_tier)?;
        }

        Ok(ArtifactRunReport {
            manifest: self.inventory.manifest.clone(),
            transfer_session: session,
            promoted_tier: target_tier,
            security_audits: self.security_audits.clone(),
        })
    }

    pub fn execute_restore_operation(
        &mut self,
        restore_operation_id: &str,
    ) -> Result<RestoreRunReport, ArtifactRuntimeError> {
        let restore_index = self
            .inventory
            .restore_operations
            .iter()
            .position(|operation| operation.restore_operation_id == restore_operation_id)
            .ok_or_else(|| {
                ArtifactRuntimeError::UnknownRestoreOperation(restore_operation_id.to_string())
            })?;

        let mut operation = self.inventory.restore_operations[restore_index].clone();
        self.authorize(
            &operation.target_device_id,
            RoleKind::CheckpointStore,
            SensitiveActionKind::ReadArtifact,
            Some(SecuredResourceKind::Checkpoint),
            Some(operation.checkpoint_id.clone()),
            None,
        )?;
        operation.source_tier =
            resolve_available_source_tier(&self.inventory, operation.source_tier)?;
        let verified_chunk_count = operation.verified_chunk_count as usize;
        let chunks = self.inventory.manifest.chunks.clone();
        operation.status = "restoring".to_string();
        operation.last_error = None;

        for chunk in chunks.iter().skip(verified_chunk_count) {
            let result = self.backend.restore_chunk(&operation, chunk)?;
            if operation.require_integrity_verification && !result.verified {
                operation.status = "failed".to_string();
                operation.last_error = Some(format!(
                    "integrity verification failed for {}",
                    chunk.chunk_id
                ));
                self.inventory.restore_operations[restore_index] = operation.clone();
                return Err(ArtifactRuntimeError::IntegrityVerificationFailed {
                    chunk_id: chunk.chunk_id.clone(),
                });
            }
            operation.bytes_restored = operation
                .bytes_restored
                .saturating_add(result.bytes_restored);
            operation.verified_chunk_count = chunk.chunk_index + 1;
        }

        operation.status = "complete".to_string();
        operation.bytes_restored = operation.bytes_total;
        operation.completed_at = Some(now_rfc3339()?);
        self.inventory.restore_operations[restore_index] = operation.clone();

        Ok(RestoreRunReport {
            restore_operation: operation,
            security_audits: self.security_audits.clone(),
        })
    }

    pub fn enforce_retention(
        &mut self,
        observed_at: &str,
    ) -> Result<ArtifactRetentionReport, ArtifactRuntimeError> {
        let mut retain_hot = false;
        let mut retain_warm = false;
        let mut delete_eligible = !self.inventory.retention_policies.is_empty();

        for policy in &self.inventory.retention_policies {
            retain_hot |=
                policy.pinned || timestamp_active(policy.keep_hot_until.as_deref(), observed_at);
            retain_warm |=
                policy.pinned || timestamp_active(policy.keep_warm_until.as_deref(), observed_at);
            if policy.pinned || !timestamp_expired(&policy.delete_after, observed_at) {
                delete_eligible = false;
            }
        }
        retain_warm |= retain_hot;

        let mut demoted_tiers = Vec::new();
        if !retain_hot && demote_tier_location(&mut self.inventory, ArtifactTier::Hot)? {
            demoted_tiers.push(ArtifactTier::Hot);
        }
        if !retain_warm && demote_tier_location(&mut self.inventory, ArtifactTier::Warm)? {
            demoted_tiers.push(ArtifactTier::Warm);
        }

        let retained_tiers = self
            .inventory
            .manifest
            .tiers
            .iter()
            .filter(|tier| tier.available)
            .map(|tier| tier.tier)
            .collect();

        Ok(ArtifactRetentionReport {
            manifest: self.inventory.manifest.clone(),
            demoted_tiers,
            retained_tiers,
            delete_eligible,
            security_audits: self.security_audits.clone(),
        })
    }

    pub fn execute_cleanup(
        &mut self,
        scope: &str,
        observed_at: &str,
    ) -> Result<ArtifactCleanupRunReport, ArtifactRuntimeError> {
        let retention = self.enforce_retention(observed_at)?;
        let artifact_inactive = self
            .inventory
            .transfer_sessions
            .iter()
            .all(|session| !session_is_active(session.status.as_str()))
            && self
                .inventory
                .restore_operations
                .iter()
                .all(|operation| !restore_is_active(operation.status.as_str()));

        let candidate_count = u32::from(retention.delete_eligible);
        let deleted_artifact = retention.delete_eligible && artifact_inactive;
        let deleted_lineage = deleted_artifact && self.inventory.lineage.is_some();
        let reclaimed_bytes = if deleted_artifact {
            self.inventory.manifest.size_bytes
        } else {
            0
        };

        let cleanup_run = ArtifactCleanupRecord {
            cleanup_run_id: format!(
                "{}-cleanup-{}",
                self.inventory.manifest.artifact_id,
                observed_at.replace(':', "-")
            ),
            scope: scope.to_string(),
            status: if deleted_artifact {
                "complete".to_string()
            } else {
                "skipped".to_string()
            },
            candidate_count,
            deleted_count: u32::from(deleted_artifact),
            reclaimed_bytes,
            started_at: observed_at.to_string(),
            completed_at: Some(observed_at.to_string()),
            last_error: None,
        };

        if deleted_artifact {
            for location in &mut self.inventory.tier_locations {
                location.available = false;
                location.updated_at = observed_at.to_string();
            }
            self.inventory.manifest.tiers.clear();
            self.inventory.lineage = None;
        }

        Ok(ArtifactCleanupRunReport {
            cleanup_run,
            deleted_artifact,
            deleted_lineage,
            security_audits: self.security_audits.clone(),
        })
    }

    pub fn apply_failover_decision(
        &mut self,
        decision: &FailoverDecision,
    ) -> Result<(), ArtifactRuntimeError> {
        if decision.role != RoleKind::CheckpointStore {
            return Err(ArtifactRuntimeError::UnsupportedFailoverRole {
                role: decision.role,
            });
        }
        if decision.resume.mode != ResumeMode::RequiresCheckpointTransfer {
            return Err(ArtifactRuntimeError::UnsupportedResumeMode {
                role: decision.role,
                resume_mode: decision.resume.mode,
            });
        }

        let replacement_device_id = decision
            .resume
            .next_state_owner_device_id
            .clone()
            .or_else(|| decision.target_participant_device_ids.first().cloned())
            .ok_or(ArtifactRuntimeError::MissingReplacementDevice {
                role: decision.role,
            })?;
        if let Some(source_device_id) = decision
            .checkpoint_fallback
            .source_device_id
            .clone()
            .or_else(|| decision.transfer_source_device_id.clone())
        {
            self.authorize(
                &replacement_device_id,
                RoleKind::CheckpointStore,
                SensitiveActionKind::ConnectPeer,
                None,
                None,
                Some(source_device_id),
            )?;
        }

        let lost_device_ids = match &decision.strategy {
            RegroupStrategy::Replace {
                lost_device_ids, ..
            } => lost_device_ids.clone(),
            RegroupStrategy::Shrink { removed_device_ids } => removed_device_ids.clone(),
            RegroupStrategy::Fail { lost_device_ids } => lost_device_ids.clone(),
            RegroupStrategy::None => Vec::new(),
        };

        for session in &mut self.inventory.transfer_sessions {
            if let Some(checkpoint_id) = decision.checkpoint_fallback.checkpoint_id.as_ref() {
                if session.checkpoint_id.as_deref() == Some(checkpoint_id) {
                    session.status = "awaiting_checkpoint_restore".to_string();
                    session.last_error = None;
                    session.updated_at = now_rfc3339()?;
                }
            }
        }

        for operation in &mut self.inventory.restore_operations {
            if let Some(checkpoint_id) = decision.checkpoint_fallback.checkpoint_id.as_ref() {
                if operation.checkpoint_id == *checkpoint_id {
                    operation.target_device_id = replacement_device_id.clone();
                    operation.status = "awaiting_checkpoint_restore".to_string();
                    operation.last_error = None;
                }
            }
        }

        if let Some(source_device_id) = decision.checkpoint_fallback.source_device_id.as_ref() {
            if lost_device_ids
                .iter()
                .any(|device_id| device_id == source_device_id)
            {
                if let Some(target_tier) = decision.checkpoint_fallback.target_device_id.as_ref() {
                    let _ = target_tier;
                }
            }
        }

        self.active_failover = Some(ActiveFailoverState {
            decision: decision.clone(),
            replacement_device_id,
        });
        Ok(())
    }

    pub fn inventory(&self) -> &ArtifactRuntimeInventory {
        &self.inventory
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    fn authorize(
        &mut self,
        principal_device_id: &str,
        role: RoleKind,
        action: SensitiveActionKind,
        resource_kind: Option<SecuredResourceKind>,
        resource_id: Option<String>,
        target_device_id: Option<String>,
    ) -> Result<(), ArtifactRuntimeError> {
        let snapshot =
            self.security
                .get(principal_device_id)
                .ok_or(ArtifactRuntimeError::SecurityDenied {
                    action,
                    reason: AuthorizationDeniedReason::AttestationExpired,
                })?;
        let request = AuthorizationRequest {
            request_id: format!(
                "{}-{:?}-{}",
                self.inventory.manifest.job_id,
                action,
                resource_id
                    .clone()
                    .or_else(|| target_device_id.clone())
                    .unwrap_or_else(|| principal_device_id.to_string())
            ),
            network_id: self.network_id.clone(),
            principal_device_id: Some(principal_device_id.to_string()),
            principal_user_id: None,
            action,
            role: Some(role),
            workload_kind: Some(self.inventory.manifest.workload_kind),
            resource_kind,
            resource_id,
            target_device_id,
        };
        let decision = authorize_runtime_request(snapshot, &request);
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
            target_device_id: request.target_device_id.clone(),
            policy_ids: decision.policy_ids.clone(),
            occurred_at: now_rfc3339()?,
            detail: decision
                .denied_reason
                .map(|reason| format!("{reason:?}"))
                .or_else(|| Some("allowed".to_string())),
        });
        match decision.status {
            AuthorizationStatus::Allowed => Ok(()),
            AuthorizationStatus::Denied => Err(ArtifactRuntimeError::SecurityDenied {
                action,
                reason: decision
                    .denied_reason
                    .unwrap_or(AuthorizationDeniedReason::CapabilityMissing),
            }),
        }
    }
}

fn validate_runtime_security(
    seed: &ArtifactRuntimeSeed,
    security_audits: &mut Vec<SensitiveActionAuditEvent>,
) -> Result<(), ArtifactRuntimeError> {
    let manifest_device_id = seed.inventory.manifest.created_by_device_id.clone();
    authorize_seed_request(
        seed,
        security_audits,
        &manifest_device_id,
        RoleKind::CheckpointStore,
        SensitiveActionKind::ClaimRole,
        None,
        None,
        None,
    )?;
    for transfer_session in &seed.inventory.transfer_sessions {
        let resource_id = transfer_session
            .checkpoint_id
            .clone()
            .unwrap_or_else(|| seed.inventory.manifest.artifact_id.clone());
        authorize_seed_request(
            seed,
            security_audits,
            &manifest_device_id,
            RoleKind::CheckpointStore,
            SensitiveActionKind::ReadArtifact,
            Some(SecuredResourceKind::Checkpoint),
            Some(resource_id.clone()),
            None,
        )?;
        authorize_seed_request(
            seed,
            security_audits,
            &manifest_device_id,
            RoleKind::CheckpointStore,
            SensitiveActionKind::WriteArtifact,
            Some(SecuredResourceKind::Checkpoint),
            Some(resource_id),
            None,
        )?;
    }
    for restore_operation in &seed.inventory.restore_operations {
        authorize_seed_request(
            seed,
            security_audits,
            &restore_operation.target_device_id,
            RoleKind::CheckpointStore,
            SensitiveActionKind::ClaimRole,
            None,
            None,
            None,
        )?;
        authorize_seed_request(
            seed,
            security_audits,
            &restore_operation.target_device_id,
            RoleKind::CheckpointStore,
            SensitiveActionKind::ReadArtifact,
            Some(SecuredResourceKind::Checkpoint),
            Some(restore_operation.checkpoint_id.clone()),
            None,
        )?;
    }
    Ok(())
}

fn authorize_seed_request(
    seed: &ArtifactRuntimeSeed,
    security_audits: &mut Vec<SensitiveActionAuditEvent>,
    principal_device_id: &str,
    role: RoleKind,
    action: SensitiveActionKind,
    resource_kind: Option<SecuredResourceKind>,
    resource_id: Option<String>,
    target_device_id: Option<String>,
) -> Result<(), ArtifactRuntimeError> {
    let snapshot =
        seed.security
            .get(principal_device_id)
            .ok_or(ArtifactRuntimeError::SecurityDenied {
                action,
                reason: AuthorizationDeniedReason::AttestationExpired,
            })?;
    let request = AuthorizationRequest {
        request_id: format!(
            "{}-{:?}-{}",
            seed.inventory.manifest.job_id,
            action,
            resource_id
                .clone()
                .or_else(|| target_device_id.clone())
                .unwrap_or_else(|| principal_device_id.to_string())
        ),
        network_id: seed.network_id.clone(),
        principal_device_id: Some(principal_device_id.to_string()),
        principal_user_id: None,
        action,
        role: Some(role),
        workload_kind: Some(seed.inventory.manifest.workload_kind),
        resource_kind,
        resource_id,
        target_device_id,
    };
    let decision = authorize_runtime_request(snapshot, &request);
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
        target_device_id: request.target_device_id.clone(),
        policy_ids: decision.policy_ids.clone(),
        occurred_at: now_rfc3339()?,
        detail: decision
            .denied_reason
            .map(|reason| format!("{reason:?}"))
            .or_else(|| Some("allowed".to_string())),
    });
    if decision.status == AuthorizationStatus::Denied {
        return Err(ArtifactRuntimeError::SecurityDenied {
            action,
            reason: decision
                .denied_reason
                .unwrap_or(AuthorizationDeniedReason::CapabilityMissing),
        });
    }
    Ok(())
}

fn promote_tier_location(
    inventory: &mut ArtifactRuntimeInventory,
    target_tier: ArtifactTier,
) -> Result<(), ArtifactRuntimeError> {
    let location = inventory
        .tier_locations
        .iter_mut()
        .find(|location| location.tier == target_tier)
        .ok_or(ArtifactRuntimeError::MissingTierLocation { tier: target_tier })?;
    location.available = true;
    location.updated_at = now_rfc3339()?;

    match inventory
        .manifest
        .tiers
        .iter_mut()
        .find(|tier| tier.tier == target_tier)
    {
        Some(tier) => {
            tier.available = true;
            tier.storage_uri = location.storage_uri.clone();
            tier.content_hash = location.content_hash.clone();
            tier.size_bytes = location.size_bytes;
        }
        None => {
            inventory
                .manifest
                .tiers
                .push(zipml_shared::ArtifactTierLocation {
                    tier: target_tier,
                    storage_uri: location.storage_uri.clone(),
                    content_hash: location.content_hash.clone(),
                    size_bytes: location.size_bytes,
                    available: true,
                });
        }
    }

    Ok(())
}

fn demote_tier_location(
    inventory: &mut ArtifactRuntimeInventory,
    target_tier: ArtifactTier,
) -> Result<bool, ArtifactRuntimeError> {
    let mut changed = false;
    if let Some(location) = inventory
        .tier_locations
        .iter_mut()
        .find(|location| location.tier == target_tier)
    {
        if location.available {
            location.available = false;
            location.updated_at = now_rfc3339()?;
            changed = true;
        }
    }

    if let Some(tier) = inventory
        .manifest
        .tiers
        .iter_mut()
        .find(|tier| tier.tier == target_tier)
    {
        if tier.available {
            tier.available = false;
            changed = true;
        }
    }

    Ok(changed)
}

fn resolve_available_source_tier(
    inventory: &ArtifactRuntimeInventory,
    preferred_tier: ArtifactTier,
) -> Result<ArtifactTier, ArtifactRuntimeError> {
    tier_fallback_order(preferred_tier)
        .into_iter()
        .find(|tier| tier_available(inventory, *tier))
        .ok_or(ArtifactRuntimeError::NoAvailableTierFallback { preferred_tier })
}

fn tier_fallback_order(preferred_tier: ArtifactTier) -> [ArtifactTier; 3] {
    match preferred_tier {
        ArtifactTier::Hot => [ArtifactTier::Hot, ArtifactTier::Warm, ArtifactTier::Cold],
        ArtifactTier::Warm => [ArtifactTier::Warm, ArtifactTier::Cold, ArtifactTier::Hot],
        ArtifactTier::Cold => [ArtifactTier::Cold, ArtifactTier::Warm, ArtifactTier::Hot],
    }
}

fn tier_available(inventory: &ArtifactRuntimeInventory, tier: ArtifactTier) -> bool {
    inventory
        .tier_locations
        .iter()
        .find(|location| location.tier == tier)
        .map(|location| location.available)
        .or_else(|| {
            inventory
                .manifest
                .tiers
                .iter()
                .find(|location| location.tier == tier)
                .map(|location| location.available)
        })
        .unwrap_or(false)
}

fn session_is_active(status: &str) -> bool {
    matches!(
        status,
        "streaming" | "awaiting_checkpoint_restore" | "queued" | "running"
    )
}

fn restore_is_active(status: &str) -> bool {
    matches!(
        status,
        "verifying" | "restoring" | "awaiting_checkpoint_restore" | "queued" | "running"
    )
}

fn timestamp_active(boundary: Option<&str>, observed_at: &str) -> bool {
    boundary.is_some_and(|boundary| boundary >= observed_at)
}

fn timestamp_expired(boundary: &str, observed_at: &str) -> bool {
    boundary < observed_at
}

fn now_rfc3339() -> Result<String, ArtifactRuntimeError> {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .map_err(|error| ArtifactRuntimeError::Backend(error.to_string()))
}
