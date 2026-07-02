use serde::{Deserialize, Serialize};

use crate::transport::TransportPolicy;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ConnectivityPath {
    Direct,
    Relayed,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ConnectivityAttachmentKind {
    Libp2pRelay,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ConnectivityAttachment {
    pub kind: ConnectivityAttachmentKind,
    pub endpoint: String,
    pub priority: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NetworkConnectivity {
    pub preferred_path: ConnectivityPath,
    #[serde(default)]
    pub attachments: Vec<ConnectivityAttachment>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ConnectivityStatus {
    Unknown,
    Connected,
    Degraded,
    Disconnected,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceConnectivityState {
    pub active_path: ConnectivityPath,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_endpoint: Option<String>,
    pub status: ConnectivityStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DirectCandidateTransport {
    Quic,
    Tcp,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DirectCandidateScope {
    Public,
    Dns,
    Private,
    Loopback,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DirectCandidateSource {
    LocalListen,
    ObservedExternal,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DirectPeerCandidate {
    pub endpoint: String,
    pub transport: DirectCandidateTransport,
    pub scope: DirectCandidateScope,
    pub source: DirectCandidateSource,
    pub priority: u32,
    pub last_updated_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PunchPathReason {
    RelayPath,
    DegradedConnectivity,
    PrivateReachabilityOnly,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PunchPathStrategy {
    SimultaneousDial,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerPunchPlan {
    pub source_device_id: String,
    pub target_device_id: String,
    pub target_peer_id: String,
    pub strategy: PunchPathStrategy,
    pub reason: PunchPathReason,
    pub relay_rendezvous_required: bool,
    pub attempt_window_ms: u64,
    pub issued_at_ms: u64,
    #[serde(default)]
    pub target_candidates: Vec<DirectPeerCandidate>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TierCapacityUnits {
    pub tier0: u32,
    pub tier1: u32,
    pub tier2: u32,
    pub tier3: u32,
    pub tier4: u32,
}

impl Default for TierCapacityUnits {
    fn default() -> Self {
        Self {
            tier0: 1,
            tier1: 2,
            tier2: 4,
            tier3: 8,
            tier4: 16,
        }
    }
}

/// Preserves Mesh's capacity governance shape while generalizing it to all
/// zipml workload classes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkSchedulingPolicy {
    pub submitter_active_job_soft_cap: u32,
    pub model_active_job_soft_cap_divisor: u32,
    #[serde(default)]
    pub capacity_unit_soft_cap_divisor: u32,
    #[serde(default)]
    pub tier_capacity_units: TierCapacityUnits,
}

impl Default for WorkSchedulingPolicy {
    fn default() -> Self {
        Self {
            submitter_active_job_soft_cap: 1,
            model_active_job_soft_cap_divisor: 2,
            capacity_unit_soft_cap_divisor: 2,
            tier_capacity_units: TierCapacityUnits::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NetworkSettings {
    pub connectivity: NetworkConnectivity,
    #[serde(default)]
    pub scheduling_policy: WorkSchedulingPolicy,
    #[serde(default)]
    pub transport_policy: TransportPolicy,
}
