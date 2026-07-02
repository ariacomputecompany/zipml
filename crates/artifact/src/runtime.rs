use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;
use zipml_shared::{
    ArtifactTier, FailoverDecision, RegroupStrategy, ResumeMode, RoleKind,
};

use crate::backend::ArtifactBackend;
use crate::types::{
    ActiveFailoverState, ArtifactRunReport, ArtifactRuntimeError, ArtifactRuntimeInventory,
    ArtifactRuntimeSeed, RestoreRunReport,
};

pub struct ArtifactRuntime<B> {
    inventory: ArtifactRuntimeInventory,
    backend: B,
    active_failover: Option<ActiveFailoverState>,
}

impl<B: ArtifactBackend> ArtifactRuntime<B> {
    pub fn new(seed: ArtifactRuntimeSeed, backend: B) -> Self {
        Self {
            inventory: seed.inventory,
            backend,
            active_failover: None,
        }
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
            .ok_or_else(|| ArtifactRuntimeError::UnknownTransferSession(transfer_session_id.to_string()))?;

        let mut session = self.inventory.transfer_sessions[transfer_index].clone();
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
                session.last_error = Some(format!("integrity verification failed for {}", chunk.chunk_id));
                session.updated_at = now_rfc3339()?;
                self.inventory.transfer_sessions[transfer_index] = session;
                return Err(ArtifactRuntimeError::IntegrityVerificationFailed {
                    chunk_id: chunk.chunk_id.clone(),
                });
            }
            session.bytes_transferred = session.bytes_transferred.saturating_add(result.bytes_moved);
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
        let verified_chunk_count = operation.verified_chunk_count as usize;
        let chunks = self.inventory.manifest.chunks.clone();
        operation.status = "restoring".to_string();
        operation.last_error = None;

        for chunk in chunks.iter().skip(verified_chunk_count) {
            let result = self.backend.restore_chunk(&operation, chunk)?;
            if operation.require_integrity_verification && !result.verified {
                operation.status = "failed".to_string();
                operation.last_error =
                    Some(format!("integrity verification failed for {}", chunk.chunk_id));
                self.inventory.restore_operations[restore_index] = operation.clone();
                return Err(ArtifactRuntimeError::IntegrityVerificationFailed {
                    chunk_id: chunk.chunk_id.clone(),
                });
            }
            operation.bytes_restored = operation.bytes_restored.saturating_add(result.bytes_restored);
            operation.verified_chunk_count = chunk.chunk_index + 1;
        }

        operation.status = "complete".to_string();
        operation.bytes_restored = operation.bytes_total;
        operation.completed_at = Some(now_rfc3339()?);
        self.inventory.restore_operations[restore_index] = operation.clone();

        Ok(RestoreRunReport {
            restore_operation: operation,
        })
    }

    pub fn apply_failover_decision(
        &mut self,
        decision: &FailoverDecision,
    ) -> Result<(), ArtifactRuntimeError> {
        if decision.role != RoleKind::CheckpointStore {
            return Err(ArtifactRuntimeError::UnsupportedFailoverRole { role: decision.role });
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

        let lost_device_ids = match &decision.strategy {
            RegroupStrategy::Replace { lost_device_ids, .. } => lost_device_ids.clone(),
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
                if operation.checkpoint_id == *checkpoint_id
                {
                    operation.target_device_id = replacement_device_id.clone();
                    operation.status = "awaiting_checkpoint_restore".to_string();
                    operation.last_error = None;
                }
            }
        }

        if let Some(source_device_id) = decision.checkpoint_fallback.source_device_id.as_ref() {
            if lost_device_ids.iter().any(|device_id| device_id == source_device_id) {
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

    match inventory.manifest.tiers.iter_mut().find(|tier| tier.tier == target_tier) {
        Some(tier) => {
            tier.available = true;
            tier.storage_uri = location.storage_uri.clone();
            tier.content_hash = location.content_hash.clone();
            tier.size_bytes = location.size_bytes;
        }
        None => {
            inventory.manifest.tiers.push(zipml_shared::ArtifactTierLocation {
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

fn now_rfc3339() -> Result<String, ArtifactRuntimeError> {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .map_err(|error| ArtifactRuntimeError::Backend(error.to_string()))
}
