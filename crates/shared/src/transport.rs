use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

use crate::runtime::TransportCapabilityTier;
use crate::{
    authorize_runtime_request, AuthorizationDeniedReason, AuthorizationRequest,
    AuthorizationStatus, RoleKind, RuntimeSecuritySnapshot, SensitiveActionAuditEvent,
    SensitiveActionKind, WorkloadKind,
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(rename_all = "snake_case")]
pub enum TransportTrafficClass {
    Control,
    Rollout,
    ModelSync,
    Checkpoint,
    Replay,
    Evaluation,
}

impl TransportTrafficClass {
    pub const ALL: [Self; 6] = [
        Self::Control,
        Self::Rollout,
        Self::ModelSync,
        Self::Checkpoint,
        Self::Replay,
        Self::Evaluation,
    ];
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TransportQueueDirection {
    Ingress,
    Egress,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TransportPathKind {
    DirectQuic,
    DirectTcp,
    Relay,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TransportSelectionReason {
    ClassPreferredFastPath,
    PeerCapabilityFallback,
    RelayRequiredForReachability,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TransportAdmissionRejectionReason {
    QueueItemBudgetExceeded,
    QueueByteBudgetExceeded,
    PayloadTooLarge,
    NoViablePath,
    TrafficClassNotConfigured,
    PeerBlocked,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TransportDropReason {
    QueueOverflow,
    OversizedPayload,
    NoViablePath,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TransportBandwidthLimitReason {
    RequestedBelowGuaranteedFloor,
    CappedByClassMaximum,
    WeightedFairShare,
    ExhaustedGlobalBudget,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportQueueBudget {
    pub max_items: u32,
    pub max_bytes: u64,
    pub max_payload_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportClassPolicy {
    pub traffic_class: TransportTrafficClass,
    pub ingress: TransportQueueBudget,
    pub egress: TransportQueueBudget,
    pub priority_weight: u32,
    pub fairness_weight: u32,
    pub guaranteed_bandwidth_bytes_per_sec: u64,
    pub max_bandwidth_bytes_per_sec: u64,
    pub burst_bytes: u64,
    pub preferred_path: TransportPathKind,
    pub allow_relay_fallback: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportPolicy {
    pub fairness_window_ms: u64,
    pub classes: Vec<TransportClassPolicy>,
}

impl Default for TransportPolicy {
    fn default() -> Self {
        Self {
            fairness_window_ms: 1_000,
            classes: vec![
                TransportClassPolicy {
                    traffic_class: TransportTrafficClass::Control,
                    ingress: TransportQueueBudget {
                        max_items: 512,
                        max_bytes: 16 * 1024 * 1024,
                        max_payload_bytes: 256 * 1024,
                    },
                    egress: TransportQueueBudget {
                        max_items: 512,
                        max_bytes: 16 * 1024 * 1024,
                        max_payload_bytes: 256 * 1024,
                    },
                    priority_weight: 16,
                    fairness_weight: 4,
                    guaranteed_bandwidth_bytes_per_sec: 8 * 1024 * 1024,
                    max_bandwidth_bytes_per_sec: 32 * 1024 * 1024,
                    burst_bytes: 512 * 1024,
                    preferred_path: TransportPathKind::Relay,
                    allow_relay_fallback: true,
                },
                TransportClassPolicy {
                    traffic_class: TransportTrafficClass::Rollout,
                    ingress: TransportQueueBudget {
                        max_items: 2_048,
                        max_bytes: 512 * 1024 * 1024,
                        max_payload_bytes: 8 * 1024 * 1024,
                    },
                    egress: TransportQueueBudget {
                        max_items: 2_048,
                        max_bytes: 512 * 1024 * 1024,
                        max_payload_bytes: 8 * 1024 * 1024,
                    },
                    priority_weight: 12,
                    fairness_weight: 4,
                    guaranteed_bandwidth_bytes_per_sec: 64 * 1024 * 1024,
                    max_bandwidth_bytes_per_sec: 512 * 1024 * 1024,
                    burst_bytes: 32 * 1024 * 1024,
                    preferred_path: TransportPathKind::DirectQuic,
                    allow_relay_fallback: true,
                },
                TransportClassPolicy {
                    traffic_class: TransportTrafficClass::ModelSync,
                    ingress: TransportQueueBudget {
                        max_items: 1_024,
                        max_bytes: 2 * 1024 * 1024 * 1024,
                        max_payload_bytes: 64 * 1024 * 1024,
                    },
                    egress: TransportQueueBudget {
                        max_items: 1_024,
                        max_bytes: 2 * 1024 * 1024 * 1024,
                        max_payload_bytes: 64 * 1024 * 1024,
                    },
                    priority_weight: 14,
                    fairness_weight: 5,
                    guaranteed_bandwidth_bytes_per_sec: 96 * 1024 * 1024,
                    max_bandwidth_bytes_per_sec: 1024 * 1024 * 1024,
                    burst_bytes: 64 * 1024 * 1024,
                    preferred_path: TransportPathKind::DirectQuic,
                    allow_relay_fallback: false,
                },
                TransportClassPolicy {
                    traffic_class: TransportTrafficClass::Checkpoint,
                    ingress: TransportQueueBudget {
                        max_items: 256,
                        max_bytes: 4 * 1024 * 1024 * 1024,
                        max_payload_bytes: 256 * 1024 * 1024,
                    },
                    egress: TransportQueueBudget {
                        max_items: 256,
                        max_bytes: 4 * 1024 * 1024 * 1024,
                        max_payload_bytes: 256 * 1024 * 1024,
                    },
                    priority_weight: 8,
                    fairness_weight: 3,
                    guaranteed_bandwidth_bytes_per_sec: 32 * 1024 * 1024,
                    max_bandwidth_bytes_per_sec: 768 * 1024 * 1024,
                    burst_bytes: 128 * 1024 * 1024,
                    preferred_path: TransportPathKind::DirectTcp,
                    allow_relay_fallback: true,
                },
                TransportClassPolicy {
                    traffic_class: TransportTrafficClass::Replay,
                    ingress: TransportQueueBudget {
                        max_items: 1_024,
                        max_bytes: 1024 * 1024 * 1024,
                        max_payload_bytes: 32 * 1024 * 1024,
                    },
                    egress: TransportQueueBudget {
                        max_items: 1_024,
                        max_bytes: 1024 * 1024 * 1024,
                        max_payload_bytes: 32 * 1024 * 1024,
                    },
                    priority_weight: 6,
                    fairness_weight: 3,
                    guaranteed_bandwidth_bytes_per_sec: 24 * 1024 * 1024,
                    max_bandwidth_bytes_per_sec: 512 * 1024 * 1024,
                    burst_bytes: 48 * 1024 * 1024,
                    preferred_path: TransportPathKind::DirectTcp,
                    allow_relay_fallback: true,
                },
                TransportClassPolicy {
                    traffic_class: TransportTrafficClass::Evaluation,
                    ingress: TransportQueueBudget {
                        max_items: 512,
                        max_bytes: 256 * 1024 * 1024,
                        max_payload_bytes: 4 * 1024 * 1024,
                    },
                    egress: TransportQueueBudget {
                        max_items: 512,
                        max_bytes: 256 * 1024 * 1024,
                        max_payload_bytes: 4 * 1024 * 1024,
                    },
                    priority_weight: 10,
                    fairness_weight: 3,
                    guaranteed_bandwidth_bytes_per_sec: 16 * 1024 * 1024,
                    max_bandwidth_bytes_per_sec: 256 * 1024 * 1024,
                    burst_bytes: 16 * 1024 * 1024,
                    preferred_path: TransportPathKind::DirectQuic,
                    allow_relay_fallback: true,
                },
            ],
        }
    }
}

impl TransportPolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.fairness_window_ms == 0 {
            return Err("transport fairness_window_ms must be positive".to_string());
        }

        let seen: BTreeSet<_> = self
            .classes
            .iter()
            .map(|class| class.traffic_class)
            .collect();
        if seen.len() != TransportTrafficClass::ALL.len() {
            return Err(
                "transport policy must define exactly one policy per traffic class".to_string(),
            );
        }

        for expected in TransportTrafficClass::ALL {
            let class = self.class_policy(expected).ok_or_else(|| {
                format!("missing transport policy for traffic class {expected:?}")
            })?;
            for (direction, budget) in [
                (TransportQueueDirection::Ingress, &class.ingress),
                (TransportQueueDirection::Egress, &class.egress),
            ] {
                if budget.max_items == 0 {
                    return Err(format!(
                        "transport {:?} {:?} queue must allow at least one item",
                        class.traffic_class, direction
                    ));
                }
                if budget.max_bytes == 0 || budget.max_payload_bytes == 0 {
                    return Err(format!(
                        "transport {:?} {:?} queue byte budgets must be positive",
                        class.traffic_class, direction
                    ));
                }
                if budget.max_payload_bytes > budget.max_bytes {
                    return Err(format!(
                        "transport {:?} {:?} max payload exceeds queue bytes",
                        class.traffic_class, direction
                    ));
                }
            }
            if class.priority_weight == 0 || class.fairness_weight == 0 {
                return Err(format!(
                    "transport {:?} weights must be positive",
                    class.traffic_class
                ));
            }
            if class.guaranteed_bandwidth_bytes_per_sec > class.max_bandwidth_bytes_per_sec {
                return Err(format!(
                    "transport {:?} guaranteed bandwidth exceeds class maximum",
                    class.traffic_class
                ));
            }
        }

        Ok(())
    }

    pub fn class_policy(
        &self,
        traffic_class: TransportTrafficClass,
    ) -> Option<&TransportClassPolicy> {
        self.classes
            .iter()
            .find(|class| class.traffic_class == traffic_class)
    }

    pub fn select_path(
        &self,
        traffic_class: TransportTrafficClass,
        peer: &TransportPeerCapabilities,
    ) -> Result<TransportPathSelection, TransportAdmissionRejectionReason> {
        let class = self
            .class_policy(traffic_class)
            .ok_or(TransportAdmissionRejectionReason::TrafficClassNotConfigured)?;

        let preferred_supported = match class.preferred_path {
            TransportPathKind::DirectQuic => peer.supports_direct_quic,
            TransportPathKind::DirectTcp => peer.supports_direct_tcp,
            TransportPathKind::Relay => peer.supports_relay,
        };

        if preferred_supported {
            return Ok(TransportPathSelection {
                path: class.preferred_path,
                tier: match class.preferred_path {
                    TransportPathKind::Relay => TransportCapabilityTier::RelayFallback,
                    TransportPathKind::DirectTcp => TransportCapabilityTier::DirectTcp,
                    TransportPathKind::DirectQuic => TransportCapabilityTier::DirectPreferred,
                },
                reason: TransportSelectionReason::ClassPreferredFastPath,
            });
        }

        if peer.supports_direct_quic {
            return Ok(TransportPathSelection {
                path: TransportPathKind::DirectQuic,
                tier: TransportCapabilityTier::DirectPreferred,
                reason: TransportSelectionReason::PeerCapabilityFallback,
            });
        }
        if peer.supports_direct_tcp {
            return Ok(TransportPathSelection {
                path: TransportPathKind::DirectTcp,
                tier: TransportCapabilityTier::DirectTcp,
                reason: TransportSelectionReason::PeerCapabilityFallback,
            });
        }
        if class.allow_relay_fallback && peer.supports_relay {
            return Ok(TransportPathSelection {
                path: TransportPathKind::Relay,
                tier: TransportCapabilityTier::RelayFallback,
                reason: TransportSelectionReason::RelayRequiredForReachability,
            });
        }

        Err(TransportAdmissionRejectionReason::NoViablePath)
    }

    pub fn admit(
        &self,
        direction: TransportQueueDirection,
        occupancy: &TransportQueueOccupancy,
        envelope: &TransportEnvelope,
        peer: &TransportPeerCapabilities,
    ) -> TransportAdmissionDecision {
        self.admit_with_security(direction, occupancy, envelope, peer, None)
    }

    pub fn admit_with_security(
        &self,
        direction: TransportQueueDirection,
        occupancy: &TransportQueueOccupancy,
        envelope: &TransportEnvelope,
        peer: &TransportPeerCapabilities,
        security: Option<&TransportSecurityContext>,
    ) -> TransportAdmissionDecision {
        if let Some(security) = security {
            let decision = security
                .authorize_peer_connect(&envelope.source_device_id, &envelope.target_device_id);
            let audit = security.audit_peer_connect(
                &envelope.source_device_id,
                &envelope.target_device_id,
                &decision,
            );
            if decision.status == AuthorizationStatus::Denied {
                return TransportAdmissionDecision::rejected_with_audit(
                    TransportAdmissionRejectionReason::PeerBlocked,
                    audit,
                    decision
                        .denied_reason
                        .unwrap_or(AuthorizationDeniedReason::PeerBlocked),
                );
            }
            let mut admission = self.admit_without_security(direction, occupancy, envelope, peer);
            admission.security_audits.push(audit);
            return admission;
        }

        self.admit_without_security(direction, occupancy, envelope, peer)
    }

    fn admit_without_security(
        &self,
        direction: TransportQueueDirection,
        occupancy: &TransportQueueOccupancy,
        envelope: &TransportEnvelope,
        peer: &TransportPeerCapabilities,
    ) -> TransportAdmissionDecision {
        let class = match self.class_policy(envelope.traffic_class) {
            Some(class) => class,
            None => {
                return TransportAdmissionDecision::rejected(
                    TransportAdmissionRejectionReason::TrafficClassNotConfigured,
                );
            }
        };

        let budget = match direction {
            TransportQueueDirection::Ingress => &class.ingress,
            TransportQueueDirection::Egress => &class.egress,
        };

        if envelope.payload_bytes > budget.max_payload_bytes
            || envelope.payload_bytes > peer.max_payload_bytes
        {
            return TransportAdmissionDecision::rejected(
                TransportAdmissionRejectionReason::PayloadTooLarge,
            );
        }

        if occupancy.items.saturating_add(1) > budget.max_items {
            return TransportAdmissionDecision::rejected(
                TransportAdmissionRejectionReason::QueueItemBudgetExceeded,
            );
        }

        if occupancy.bytes.saturating_add(envelope.payload_bytes) > budget.max_bytes {
            return TransportAdmissionDecision::rejected(
                TransportAdmissionRejectionReason::QueueByteBudgetExceeded,
            );
        }

        match self.select_path(envelope.traffic_class, peer) {
            Ok(selection) => TransportAdmissionDecision {
                admitted: true,
                rejection_reason: None,
                selected_path: Some(selection),
                security_denied_reason: None,
                security_audits: Vec::new(),
            },
            Err(reason) => TransportAdmissionDecision::rejected(reason),
        }
    }

    pub fn allocate_bandwidth(
        &self,
        total_budget_bytes_per_sec: u64,
        demands: &[TransportBandwidthDemand],
    ) -> Vec<TransportBandwidthAllocation> {
        let mut allocations = Vec::with_capacity(demands.len());
        let mut granted: Vec<u64> = Vec::with_capacity(demands.len());
        let mut remaining = total_budget_bytes_per_sec;

        for demand in demands {
            let class = match self.class_policy(demand.traffic_class) {
                Some(class) => class,
                None => {
                    allocations.push(TransportBandwidthAllocation {
                        traffic_class: demand.traffic_class,
                        requested_bytes_per_sec: demand.requested_bytes_per_sec,
                        granted_bytes_per_sec: 0,
                        limit_reason: TransportBandwidthLimitReason::ExhaustedGlobalBudget,
                    });
                    granted.push(0);
                    continue;
                }
            };

            let floor = demand
                .requested_bytes_per_sec
                .min(class.guaranteed_bandwidth_bytes_per_sec)
                .min(class.max_bandwidth_bytes_per_sec)
                .min(remaining);
            remaining -= floor;
            granted.push(floor);
            allocations.push(TransportBandwidthAllocation {
                traffic_class: demand.traffic_class,
                requested_bytes_per_sec: demand.requested_bytes_per_sec,
                granted_bytes_per_sec: floor,
                limit_reason: if floor == demand.requested_bytes_per_sec {
                    TransportBandwidthLimitReason::RequestedBelowGuaranteedFloor
                } else if floor == class.max_bandwidth_bytes_per_sec {
                    TransportBandwidthLimitReason::CappedByClassMaximum
                } else {
                    TransportBandwidthLimitReason::WeightedFairShare
                },
            });
        }

        while remaining > 0 {
            let mut total_weight = 0u64;
            for (index, demand) in demands.iter().enumerate() {
                let class = match self.class_policy(demand.traffic_class) {
                    Some(class) => class,
                    None => continue,
                };
                let max_grant = demand
                    .requested_bytes_per_sec
                    .min(class.max_bandwidth_bytes_per_sec);
                if granted[index] < max_grant {
                    total_weight +=
                        u64::from(class.priority_weight) * u64::from(class.fairness_weight);
                }
            }

            if total_weight == 0 {
                break;
            }

            let mut progress = false;
            for (index, demand) in demands.iter().enumerate() {
                if remaining == 0 {
                    break;
                }

                let class = match self.class_policy(demand.traffic_class) {
                    Some(class) => class,
                    None => continue,
                };
                let weight = u64::from(class.priority_weight) * u64::from(class.fairness_weight);
                let max_grant = demand
                    .requested_bytes_per_sec
                    .min(class.max_bandwidth_bytes_per_sec);
                if granted[index] >= max_grant {
                    continue;
                }

                let share = (remaining * weight) / total_weight;
                let share = share.max(1);
                let delta = share.min(max_grant - granted[index]).min(remaining);
                if delta == 0 {
                    continue;
                }

                granted[index] += delta;
                remaining -= delta;
                allocations[index].granted_bytes_per_sec = granted[index];
                allocations[index].limit_reason = if granted[index] == max_grant
                    && max_grant == class.max_bandwidth_bytes_per_sec
                {
                    TransportBandwidthLimitReason::CappedByClassMaximum
                } else if granted[index] == demand.requested_bytes_per_sec {
                    TransportBandwidthLimitReason::RequestedBelowGuaranteedFloor
                } else {
                    TransportBandwidthLimitReason::WeightedFairShare
                };
                progress = true;
            }

            if !progress {
                break;
            }
        }

        for allocation in &mut allocations {
            if allocation.granted_bytes_per_sec == 0 {
                allocation.limit_reason = TransportBandwidthLimitReason::ExhaustedGlobalBudget;
            }
        }

        allocations
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportPeerCapabilities {
    pub device_id: String,
    pub supports_direct_quic: bool,
    pub supports_direct_tcp: bool,
    pub supports_relay: bool,
    pub max_payload_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportQueueOccupancy {
    pub items: u32,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportEnvelope {
    pub traffic_class: TransportTrafficClass,
    pub payload_bytes: u64,
    pub source_device_id: String,
    pub target_device_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportPathSelection {
    pub path: TransportPathKind,
    pub tier: TransportCapabilityTier,
    pub reason: TransportSelectionReason,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportAdmissionDecision {
    pub admitted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rejection_reason: Option<TransportAdmissionRejectionReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_path: Option<TransportPathSelection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub security_denied_reason: Option<AuthorizationDeniedReason>,
    #[serde(default)]
    pub security_audits: Vec<SensitiveActionAuditEvent>,
}

impl TransportAdmissionDecision {
    fn rejected(reason: TransportAdmissionRejectionReason) -> Self {
        Self {
            admitted: false,
            rejection_reason: Some(reason),
            selected_path: None,
            security_denied_reason: None,
            security_audits: Vec::new(),
        }
    }

    fn rejected_with_audit(
        reason: TransportAdmissionRejectionReason,
        audit: SensitiveActionAuditEvent,
        denied_reason: AuthorizationDeniedReason,
    ) -> Self {
        Self {
            admitted: false,
            rejection_reason: Some(reason),
            selected_path: None,
            security_denied_reason: Some(denied_reason),
            security_audits: vec![audit],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportSecurityContext {
    pub network_id: String,
    pub role: RoleKind,
    pub workload_kind: WorkloadKind,
    pub snapshots: Vec<TransportWorkerSecurity>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportWorkerSecurity {
    pub device_id: String,
    pub snapshot: RuntimeSecuritySnapshot,
}

impl TransportSecurityContext {
    fn authorize_peer_connect(
        &self,
        source_device_id: &str,
        target_device_id: &str,
    ) -> crate::AuthorizationDecision {
        let Some(snapshot) = self
            .snapshots
            .iter()
            .find(|snapshot| snapshot.device_id == source_device_id)
            .map(|snapshot| &snapshot.snapshot)
        else {
            return crate::AuthorizationDecision {
                request_id: format!("{source_device_id}-connect-{target_device_id}"),
                status: AuthorizationStatus::Denied,
                denied_reason: Some(AuthorizationDeniedReason::AttestationExpired),
                policy_ids: Vec::new(),
                audit_required: true,
                expires_at: None,
            };
        };
        authorize_runtime_request(
            snapshot,
            &AuthorizationRequest {
                request_id: format!("{source_device_id}-connect-{target_device_id}"),
                network_id: self.network_id.clone(),
                principal_device_id: Some(source_device_id.to_string()),
                principal_user_id: None,
                action: SensitiveActionKind::ConnectPeer,
                role: Some(self.role),
                workload_kind: Some(self.workload_kind),
                resource_kind: None,
                resource_id: None,
                target_device_id: Some(target_device_id.to_string()),
            },
        )
    }

    fn audit_peer_connect(
        &self,
        source_device_id: &str,
        target_device_id: &str,
        decision: &crate::AuthorizationDecision,
    ) -> SensitiveActionAuditEvent {
        SensitiveActionAuditEvent {
            audit_id: format!("audit-{}", decision.request_id),
            network_id: self.network_id.clone(),
            action: SensitiveActionKind::ConnectPeer,
            status: decision.status,
            principal_device_id: Some(source_device_id.to_string()),
            principal_user_id: None,
            role: Some(self.role),
            workload_kind: Some(self.workload_kind),
            resource_kind: None,
            resource_id: None,
            target_device_id: Some(target_device_id.to_string()),
            policy_ids: decision.policy_ids.clone(),
            occurred_at: now_rfc3339(),
            detail: decision
                .denied_reason
                .map(|reason| format!("{reason:?}"))
                .or_else(|| Some("allowed".to_string())),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportBandwidthDemand {
    pub traffic_class: TransportTrafficClass,
    pub requested_bytes_per_sec: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportBandwidthAllocation {
    pub traffic_class: TransportTrafficClass,
    pub requested_bytes_per_sec: u64,
    pub granted_bytes_per_sec: u64,
    pub limit_reason: TransportBandwidthLimitReason,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportDropAccounting {
    pub traffic_class: TransportTrafficClass,
    pub direction: TransportQueueDirection,
    pub reason: TransportDropReason,
    pub dropped_items: u64,
    pub dropped_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportClassTelemetry {
    pub traffic_class: TransportTrafficClass,
    pub ingress_depth_items: u32,
    pub ingress_depth_bytes: u64,
    pub egress_depth_items: u32,
    pub egress_depth_bytes: u64,
    pub admitted_items: u64,
    pub admitted_bytes: u64,
    pub dropped_items: u64,
    pub dropped_bytes: u64,
    pub active_peers: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current_bandwidth_bytes_per_sec: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportPeerPathStatus {
    pub source_device_id: String,
    pub target_device_id: String,
    pub traffic_class: TransportTrafficClass,
    pub selected_path: TransportPathKind,
    pub tier: TransportCapabilityTier,
    pub healthy: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransportDataplaneStatus {
    pub network_id: String,
    pub observed_at: String,
    pub classes: Vec<TransportClassTelemetry>,
    #[serde(default)]
    pub drops: Vec<TransportDropAccounting>,
    #[serde(default)]
    pub peer_paths: Vec<TransportPeerPathStatus>,
}

fn now_rfc3339() -> String {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{RolePermissionPolicyRecord, WorkerTrustRecord};

    #[test]
    fn transport_policy_validates_complete_class_coverage() {
        let policy = TransportPolicy::default();

        policy
            .validate()
            .expect("default transport policy is valid");
        assert_eq!(policy.classes.len(), TransportTrafficClass::ALL.len());
        assert!(policy
            .class_policy(TransportTrafficClass::ModelSync)
            .is_some());
    }

    #[test]
    fn transport_admission_rejects_oversized_payloads_and_queue_overflow() {
        let policy = TransportPolicy::default();
        let peer = TransportPeerCapabilities {
            device_id: "device-2".to_string(),
            supports_direct_quic: true,
            supports_direct_tcp: true,
            supports_relay: true,
            max_payload_bytes: 8 * 1024 * 1024,
        };
        let occupancy = TransportQueueOccupancy { items: 0, bytes: 0 };
        let oversized = TransportEnvelope {
            traffic_class: TransportTrafficClass::Rollout,
            payload_bytes: 9 * 1024 * 1024,
            source_device_id: "device-1".to_string(),
            target_device_id: "device-2".to_string(),
        };
        let full_queue = TransportQueueOccupancy {
            items: 2_048,
            bytes: 0,
        };
        let regular = TransportEnvelope {
            traffic_class: TransportTrafficClass::Rollout,
            payload_bytes: 1024,
            source_device_id: "device-1".to_string(),
            target_device_id: "device-2".to_string(),
        };

        let oversized_decision = policy.admit(
            TransportQueueDirection::Egress,
            &occupancy,
            &oversized,
            &peer,
        );
        let queue_decision = policy.admit(
            TransportQueueDirection::Ingress,
            &full_queue,
            &regular,
            &peer,
        );

        assert!(!oversized_decision.admitted);
        assert_eq!(
            oversized_decision.rejection_reason,
            Some(TransportAdmissionRejectionReason::PayloadTooLarge)
        );
        assert!(!queue_decision.admitted);
        assert_eq!(
            queue_decision.rejection_reason,
            Some(TransportAdmissionRejectionReason::QueueItemBudgetExceeded)
        );
    }

    #[test]
    fn transport_path_selection_and_bandwidth_allocation_avoid_starvation() {
        let policy = TransportPolicy::default();
        let relay_only_peer = TransportPeerCapabilities {
            device_id: "device-3".to_string(),
            supports_direct_quic: false,
            supports_direct_tcp: false,
            supports_relay: true,
            max_payload_bytes: 256 * 1024 * 1024,
        };
        let control_path = policy
            .select_path(TransportTrafficClass::Control, &relay_only_peer)
            .expect("control traffic can relay");
        let replay_path = policy
            .select_path(TransportTrafficClass::Replay, &relay_only_peer)
            .expect("replay traffic can relay");
        let allocations = policy.allocate_bandwidth(
            160 * 1024 * 1024,
            &[
                TransportBandwidthDemand {
                    traffic_class: TransportTrafficClass::Control,
                    requested_bytes_per_sec: 8 * 1024 * 1024,
                },
                TransportBandwidthDemand {
                    traffic_class: TransportTrafficClass::ModelSync,
                    requested_bytes_per_sec: 256 * 1024 * 1024,
                },
                TransportBandwidthDemand {
                    traffic_class: TransportTrafficClass::Replay,
                    requested_bytes_per_sec: 128 * 1024 * 1024,
                },
            ],
        );

        assert_eq!(control_path.path, TransportPathKind::Relay);
        assert_eq!(replay_path.path, TransportPathKind::Relay);
        assert_eq!(allocations[0].granted_bytes_per_sec, 8 * 1024 * 1024);
        assert!(allocations[1].granted_bytes_per_sec >= 96 * 1024 * 1024);
        assert!(allocations[2].granted_bytes_per_sec >= 24 * 1024 * 1024);
    }

    #[test]
    fn transport_admission_rejects_blocked_peer_connectivity_with_audit() {
        let policy = TransportPolicy::default();
        let peer = TransportPeerCapabilities {
            device_id: "device-2".to_string(),
            supports_direct_quic: true,
            supports_direct_tcp: true,
            supports_relay: true,
            max_payload_bytes: 8 * 1024 * 1024,
        };
        let occupancy = TransportQueueOccupancy { items: 0, bytes: 0 };
        let regular = TransportEnvelope {
            traffic_class: TransportTrafficClass::Rollout,
            payload_bytes: 1024,
            source_device_id: "device-1".to_string(),
            target_device_id: "device-2".to_string(),
        };
        let security = TransportSecurityContext {
            network_id: "net-1".to_string(),
            role: RoleKind::Actor,
            workload_kind: WorkloadKind::RlRollout,
            snapshots: vec![TransportWorkerSecurity {
                device_id: "device-1".to_string(),
                snapshot: RuntimeSecuritySnapshot {
                    worker_trust: Some(WorkerTrustRecord {
                        device_id: "device-1".to_string(),
                        network_id: "net-1".to_string(),
                        pool_id: Some("pool-a".to_string()),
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
                        rule_id: "actor-role".to_string(),
                        network_id: "net-1".to_string(),
                        role: "actor".to_string(),
                        allowed_capabilities: vec!["manage_peers".to_string()],
                        required_trust_tier: "standard".to_string(),
                        allowed_workloads: vec!["rl_rollout".to_string()],
                        allow_cross_pool_claims: false,
                        updated_at: "2026-07-01T00:00:00Z".to_string(),
                    }],
                    artifact_policies: Vec::new(),
                    peer_policies: Vec::new(),
                },
            }],
        };

        let decision = policy.admit_with_security(
            TransportQueueDirection::Egress,
            &occupancy,
            &regular,
            &peer,
            Some(&security),
        );

        assert!(!decision.admitted);
        assert_eq!(
            decision.rejection_reason,
            Some(TransportAdmissionRejectionReason::PeerBlocked)
        );
        assert_eq!(
            decision.security_denied_reason,
            Some(AuthorizationDeniedReason::PeerBlocked)
        );
        assert_eq!(decision.security_audits.len(), 1);
        assert_eq!(
            decision.security_audits[0].action,
            SensitiveActionKind::ConnectPeer
        );
    }

    #[test]
    fn transport_status_round_trips_with_drop_accounting() {
        let status = TransportDataplaneStatus {
            network_id: "net-1".to_string(),
            observed_at: "2026-07-01T04:00:00Z".to_string(),
            classes: vec![TransportClassTelemetry {
                traffic_class: TransportTrafficClass::Checkpoint,
                ingress_depth_items: 12,
                ingress_depth_bytes: 64 * 1024 * 1024,
                egress_depth_items: 8,
                egress_depth_bytes: 32 * 1024 * 1024,
                admitted_items: 128,
                admitted_bytes: 512 * 1024 * 1024,
                dropped_items: 2,
                dropped_bytes: 128 * 1024 * 1024,
                active_peers: 3,
                current_bandwidth_bytes_per_sec: Some(48 * 1024 * 1024),
            }],
            drops: vec![TransportDropAccounting {
                traffic_class: TransportTrafficClass::Checkpoint,
                direction: TransportQueueDirection::Egress,
                reason: TransportDropReason::QueueOverflow,
                dropped_items: 2,
                dropped_bytes: 128 * 1024 * 1024,
            }],
            peer_paths: vec![TransportPeerPathStatus {
                source_device_id: "device-1".to_string(),
                target_device_id: "device-4".to_string(),
                traffic_class: TransportTrafficClass::Checkpoint,
                selected_path: TransportPathKind::DirectTcp,
                tier: TransportCapabilityTier::DirectTcp,
                healthy: true,
                last_error: None,
            }],
        };

        let json = serde_json::to_string(&status).expect("serialize transport status");
        let decoded: TransportDataplaneStatus =
            serde_json::from_str(&json).expect("deserialize transport status");

        assert_eq!(
            decoded.classes[0].traffic_class,
            TransportTrafficClass::Checkpoint
        );
        assert_eq!(decoded.drops[0].reason, TransportDropReason::QueueOverflow);
        assert_eq!(
            decoded.peer_paths[0].selected_path,
            TransportPathKind::DirectTcp
        );
    }
}
