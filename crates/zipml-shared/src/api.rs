use serde::{Deserialize, Serialize};

use crate::connectivity::{
    DeviceConnectivityState, DirectPeerCandidate, NetworkConnectivity, PeerPunchPlan,
    WorkSchedulingPolicy,
};
use crate::device::DeviceCapabilities;
use crate::runtime::{ArtifactShard, RoleKind};
use crate::transport::TransportPolicy;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterDeviceRequest {
    pub device_id: String,
    pub network_id: String,
    pub name: String,
    pub public_key: Vec<u8>,
    pub peer_id: String,
    pub capabilities: DeviceCapabilities,
    #[serde(default)]
    pub supported_roles: Vec<RoleKind>,
    #[serde(default)]
    pub contributed_memory: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterDeviceResponse {
    pub success: bool,
    pub certificate: Option<Vec<u8>>,
    pub connectivity: NetworkConnectivity,
    pub message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub placement: Option<PlacementInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateNetworkRequest {
    pub network_id: String,
    pub name: String,
    pub owner_user_id: String,
    pub connectivity: NetworkConnectivity,
    #[serde(default)]
    pub scheduling_policy: WorkSchedulingPolicy,
    #[serde(default)]
    pub transport_policy: TransportPolicy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateNetworkResponse {
    pub success: bool,
    pub network: NetworkInfo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListNetworksResponse {
    pub success: bool,
    pub networks: Vec<NetworkInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NetworkInfo {
    pub network_id: String,
    pub name: String,
    pub owner_user_id: String,
    pub created_at: String,
    pub connectivity: NetworkConnectivity,
    #[serde(default)]
    pub scheduling_policy: WorkSchedulingPolicy,
    #[serde(default)]
    pub transport_policy: TransportPolicy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlacementInfo {
    pub position: u32,
    pub shard: ArtifactShard,
    pub left_neighbor: String,
    pub right_neighbor: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeartbeatRequest {
    pub connectivity_state: DeviceConnectivityState,
    #[serde(default)]
    pub listen_addrs: Vec<String>,
    #[serde(default)]
    pub direct_candidates: Vec<DirectPeerCandidate>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeartbeatResponse {
    pub success: bool,
    pub last_seen: String,
    pub connectivity_state: DeviceConnectivityState,
    pub listen_addrs: Vec<String>,
    #[serde(default)]
    pub direct_candidates: Vec<DirectPeerCandidate>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopologyVersionRequest {
    pub network_id: String,
    pub since_version: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopologyVersionResponse {
    pub current_version: u64,
    pub has_updates: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopologyResponse {
    pub workers: Vec<WorkerInfo>,
    pub topology_stable: bool,
    #[serde(default)]
    pub peer_punch_plans: Vec<PeerPunchPlan>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerInfo {
    pub device_id: String,
    pub peer_id: String,
    pub position: u32,
    pub status: String,
    pub contributed_memory: u64,
    pub shard: ArtifactShard,
    pub shard_worker_position: u32,
    pub shard_total_workers: u32,
    pub left_neighbor: String,
    pub right_neighbor: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub connectivity_state: Option<DeviceConnectivityState>,
    #[serde(default)]
    pub listen_addrs: Vec<String>,
    #[serde(default)]
    pub direct_candidates: Vec<DirectPeerCandidate>,
    #[serde(default)]
    pub supported_roles: Vec<RoleKind>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateTransferRequest {
    pub network_id: String,
    pub source_device_id: String,
    pub target_device_id: String,
    pub artifact_shard: ArtifactShard,
    pub model_version_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateTransferResponse {
    pub success: bool,
    pub transfer_id: String,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateTransferRequest {
    pub status: String,
    pub bytes_transferred: Option<u64>,
    pub total_bytes: Option<u64>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransferInfo {
    pub transfer_id: String,
    pub network_id: String,
    pub source_device_id: String,
    pub target_device_id: String,
    pub artifact_shard: ArtifactShard,
    pub model_version_id: String,
    pub status: String,
    pub bytes_transferred: u64,
    pub total_bytes: u64,
    pub progress: f32,
    pub started_at: u64,
    pub completed_at: Option<u64>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListTransfersResponse {
    pub transfers: Vec<TransferInfo>,
}
