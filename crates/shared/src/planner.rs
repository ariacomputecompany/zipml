use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::error::Error;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::domain::{CheckpointRecord, DatasetShard, ReplayTrace, TrainingJob};
use crate::observability::{canonical_observability_manifest, PlannerTelemetrySnapshot};
use crate::provider::{BackendContractDescriptor, ProviderCompatibilityClass};
use crate::runtime::{
    ArtifactShard, ExecutionGroupMember, ExecutionIslandClass, ExecutionPlan,
    ExecutionProtocolClass, RoleAssignment, RoleGroup, RoleKind, RuntimeMode,
    TransportCapabilityTier, WorkSegment, WorkloadKind,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlannerDeviceMetadata {
    #[serde(default)]
    pub device_id: String,
    pub assigned_capacity_units: u32,
    pub backend_contract: BackendContractDescriptor,
    pub throughput_multiplier: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed_tokens_per_second: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed_deferred_ratio: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed_fill_ratio: Option<f64>,
    pub instability_score: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DataLocalityKind {
    StrictLocal,
    PreferLocal,
    PortableRemote,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PlannerIntent {
    InitialPlacement,
    RefreshPlacement,
    RecoveryPlacement,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RolloutPlacementPreference {
    ColocatedPreferred,
    DisaggregatedPreferred,
    Either,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetPlacementRequirement {
    pub dataset_shard_id: String,
    pub locality_kind: DataLocalityKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preferred_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReplayPlacementRequirement {
    pub replay_trace_id: String,
    pub locality_kind: DataLocalityKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preferred_device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointPublicationRequirement {
    pub checkpoint_id: String,
    pub role: RoleKind,
    pub publication_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preferred_device_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlannerWorkloadRequest {
    pub intent: PlannerIntent,
    pub job: TrainingJob,
    pub runtime_mode: RuntimeMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_family: Option<String>,
    #[serde(default)]
    pub datasets: Vec<DatasetShard>,
    #[serde(default)]
    pub replay_traces: Vec<ReplayTrace>,
    #[serde(default)]
    pub prior_checkpoints: Vec<CheckpointRecord>,
    #[serde(default)]
    pub device_metadata: Vec<PlannerDeviceMetadata>,
    #[serde(default)]
    pub dataset_requirements: Vec<DatasetPlacementRequirement>,
    #[serde(default)]
    pub replay_requirements: Vec<ReplayPlacementRequirement>,
    #[serde(default)]
    pub checkpoint_requirements: Vec<CheckpointPublicationRequirement>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rollout_placement_preference: Option<RolloutPlacementPreference>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub handoff_memory_pressure_budget_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub topology_snapshot: Option<PlannerTopologySnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RoleGroupWorkloadPlan {
    pub role_group_id: String,
    pub workload_kind: WorkloadKind,
    pub role: RoleKind,
    pub compatibility_class: ProviderCompatibilityClass,
    #[serde(default)]
    pub dataset_shard_ids: Vec<String>,
    #[serde(default)]
    pub replay_trace_ids: Vec<String>,
    #[serde(default)]
    pub checkpoint_ids: Vec<String>,
    #[serde(default)]
    pub candidate_device_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetLocalityPlan {
    pub dataset_shard_id: String,
    pub locality_kind: DataLocalityKind,
    #[serde(default)]
    pub target_device_ids: Vec<String>,
    #[serde(default)]
    pub consumer_role_group_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReplayPlacementPlan {
    pub replay_trace_id: String,
    pub locality_kind: DataLocalityKind,
    #[serde(default)]
    pub target_device_ids: Vec<String>,
    #[serde(default)]
    pub consumer_role_group_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointPublicationPlan {
    pub checkpoint_id: String,
    pub role: RoleKind,
    #[serde(default)]
    pub target_device_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub publication_uri: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SynchronizationStrategy {
    StrictSynchronous,
    AsynchronousDecoupled,
    HybridBoundedStaleness,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryStrategy {
    ResumeFromCheckpoint,
    ReplayAndResume,
    ReplaceAndRebalance,
    PauseAndEscalate,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlannerTopologySnapshot {
    pub topology_stable: bool,
    pub direct_connectivity_fraction: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_peer_latency_ms: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExecutionIslandPlan {
    pub execution_island_id: String,
    pub workload_kind: WorkloadKind,
    pub compatibility_class: ProviderCompatibilityClass,
    pub island_class: ExecutionIslandClass,
    pub protocol_class: ExecutionProtocolClass,
    pub transport_tier: TransportCapabilityTier,
    #[serde(default)]
    pub role_group_ids: Vec<String>,
    #[serde(default)]
    pub device_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OptimizerStatePlacementPlan {
    pub role_group_id: String,
    #[serde(default)]
    pub checkpoint_ids: Vec<String>,
    #[serde(default)]
    pub target_device_ids: Vec<String>,
    pub synchronization_strategy: SynchronizationStrategy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannerWorkloadResponse {
    pub success: bool,
    pub observability_manifest_version: u32,
    pub plan: ExecutionPlan,
    #[serde(default)]
    pub role_groups: Vec<RoleGroup>,
    #[serde(default)]
    pub assignments: Vec<RoleAssignment>,
    #[serde(default)]
    pub segments: Vec<WorkSegment>,
    #[serde(default)]
    pub role_group_workloads: Vec<RoleGroupWorkloadPlan>,
    #[serde(default)]
    pub dataset_locality: Vec<DatasetLocalityPlan>,
    #[serde(default)]
    pub replay_placement: Vec<ReplayPlacementPlan>,
    #[serde(default)]
    pub checkpoint_publication: Vec<CheckpointPublicationPlan>,
    #[serde(default)]
    pub execution_islands: Vec<ExecutionIslandPlan>,
    #[serde(default)]
    pub optimizer_state_placement: Vec<OptimizerStatePlacementPlan>,
    pub rollout_placement_preference: RolloutPlacementPreference,
    pub synchronization_strategy: SynchronizationStrategy,
    pub recovery_strategy: RecoveryStrategy,
    pub planner_telemetry: PlannerTelemetrySnapshot,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannerError {
    pub code: &'static str,
    pub message: String,
}

impl PlannerError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl fmt::Display for PlannerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl Error for PlannerError {}

#[derive(Debug, Clone, Default)]
pub struct PlannerService;

impl PlannerService {
    pub fn plan(request: &PlannerWorkloadRequest) -> Result<PlannerWorkloadResponse, PlannerError> {
        let model_family = request
            .model_family
            .clone()
            .unwrap_or_else(|| request.job.model_version_id.clone());
        let rollout_placement_preference = request
            .rollout_placement_preference
            .unwrap_or(RolloutPlacementPreference::Either);
        let synchronization_strategy = synchronization_strategy(request)?;
        let device_inventory = DeviceInventory::from_request(request)?;
        validate_workload_inputs(request)?;
        let recovery_strategy = recovery_strategy(request, synchronization_strategy);
        let required_roles = canonical_roles(request);

        let mut islands = form_islands(request, &device_inventory, &required_roles)?;
        assign_checkpoint_store_and_auxiliary_roles(
            request,
            &device_inventory,
            &required_roles,
            &mut islands,
        )?;

        let role_groups = build_role_groups(
            request,
            &model_family,
            &required_roles,
            &islands,
            synchronization_strategy,
        )?;
        let segments = build_segments(request, &role_groups);
        let assignments = build_assignments(request, &role_groups, &segments)?;
        let role_group_workloads = build_role_group_workloads(request, &role_groups);
        let dataset_locality = build_dataset_locality(request, &role_groups)?;
        let replay_placement = build_replay_placement(request, &role_groups)?;
        let checkpoint_publication = build_checkpoint_publication(request, &role_groups)?;
        let optimizer_state_placement =
            build_optimizer_state_placement(request, &role_groups, synchronization_strategy);
        let execution_islands = islands
            .into_iter()
            .map(|island| island.into_plan())
            .collect::<Vec<_>>();

        let initial_segment_id = segments
            .first()
            .map(|segment| segment.segment_id.clone())
            .ok_or_else(|| {
                PlannerError::new("empty_plan", "planner produced no executable segments")
            })?;
        let plan = ExecutionPlan {
            plan_id: format!("plan-{}", request.job.job_id),
            runtime_mode: request.runtime_mode,
            role_groups: role_groups.clone(),
            auxiliary_groups: Vec::new(),
            segments: segments.clone(),
            initial_segment_id,
        };
        let checkpoint_locality_mismatch_count = request
            .checkpoint_requirements
            .iter()
            .filter(|requirement| {
                requirement
                    .preferred_device_id
                    .as_ref()
                    .is_some_and(|preferred| {
                        checkpoint_publication
                            .iter()
                            .find(|plan| plan.checkpoint_id == requirement.checkpoint_id)
                            .is_some_and(|plan| {
                                !plan
                                    .target_device_ids
                                    .iter()
                                    .any(|device| device == preferred)
                            })
                    })
            })
            .count() as u32;
        let mixed_provider_plan_count = if role_groups
            .iter()
            .map(|group| group.compatibility_class)
            .collect::<BTreeSet<_>>()
            .len()
            > 1
        {
            1
        } else {
            0
        };

        Ok(PlannerWorkloadResponse {
            success: true,
            observability_manifest_version: canonical_observability_manifest().schema_version,
            plan,
            role_groups,
            assignments,
            segments,
            role_group_workloads,
            dataset_locality,
            replay_placement,
            checkpoint_publication,
            execution_islands,
            optimizer_state_placement,
            rollout_placement_preference,
            synchronization_strategy,
            recovery_strategy,
            planner_telemetry: PlannerTelemetrySnapshot {
                network_id: request.job.network_id.clone(),
                planning_attempt_count: 1,
                invalid_plan_rejection_count: 0,
                mixed_provider_plan_count,
                checkpoint_locality_mismatch_count,
                updated_at: request.job.updated_at.clone(),
            },
        })
    }
}

fn validate_workload_inputs(request: &PlannerWorkloadRequest) -> Result<(), PlannerError> {
    if request.device_metadata.is_empty() {
        return Err(PlannerError::new(
            "empty_device_pool",
            "planner requires at least one device with capability metadata",
        ));
    }

    if request
        .device_metadata
        .iter()
        .any(|device| device.device_id.trim().is_empty())
    {
        return Err(PlannerError::new(
            "missing_device_identity",
            "planner device metadata must include non-empty device_id values",
        ));
    }

    for device in &request.device_metadata {
        if device.assigned_capacity_units == 0 {
            return Err(PlannerError::new(
                "zero_capacity_device",
                format!("device {} advertises zero capacity units", device.device_id),
            ));
        }
        device
            .backend_contract
            .validate_runtime_consistency()
            .map_err(|message| PlannerError::new("invalid_backend_contract", message))?;
    }

    let dataset_ids = request
        .datasets
        .iter()
        .map(|dataset| dataset.dataset_shard_id.as_str())
        .collect::<BTreeSet<_>>();
    for shard_id in &request.job.dataset_shard_ids {
        if !dataset_ids.contains(shard_id.as_str()) {
            return Err(PlannerError::new(
                "missing_dataset_shard",
                format!(
                    "job references dataset shard {} without planner metadata",
                    shard_id
                ),
            ));
        }
    }

    let replay_ids = request
        .replay_traces
        .iter()
        .map(|trace| trace.replay_trace_id.as_str())
        .collect::<BTreeSet<_>>();
    for replay_id in &request.job.replay_trace_ids {
        if !replay_ids.contains(replay_id.as_str()) {
            return Err(PlannerError::new(
                "missing_replay_trace",
                format!(
                    "job references replay trace {} without planner metadata",
                    replay_id
                ),
            ));
        }
    }

    for requirement in &request.dataset_requirements {
        if !dataset_ids.contains(requirement.dataset_shard_id.as_str()) {
            return Err(PlannerError::new(
                "unknown_dataset_requirement",
                format!(
                    "dataset locality requirement references unknown shard {}",
                    requirement.dataset_shard_id
                ),
            ));
        }
    }

    let replay_relevant = matches!(
        request.job.workload_kind,
        WorkloadKind::RlLearn | WorkloadKind::RlRollout
    ) || !request.job.replay_trace_ids.is_empty()
        || !request.replay_traces.is_empty();

    if replay_relevant {
        for requirement in &request.replay_requirements {
            if !replay_ids.contains(requirement.replay_trace_id.as_str()) {
                return Err(PlannerError::new(
                    "unknown_replay_requirement",
                    format!(
                        "replay locality requirement references unknown trace {}",
                        requirement.replay_trace_id
                    ),
                ));
            }
        }
    }

    match request.job.workload_kind {
        WorkloadKind::Sft
        | WorkloadKind::AdapterSft
        | WorkloadKind::Dpo
        | WorkloadKind::Orpo
        | WorkloadKind::Kto
        | WorkloadKind::OnlineDpo
        | WorkloadKind::RewardModel
        | WorkloadKind::SyncTrain
        | WorkloadKind::AsyncTrain => {
            if request.job.dataset_shard_ids.is_empty() {
                return Err(PlannerError::new(
                    "dataset_required",
                    format!(
                        "workload {:?} requires at least one dataset shard",
                        request.job.workload_kind
                    ),
                ));
            }
        }
        _ => {}
    }

    match request.job.workload_kind {
        WorkloadKind::RlLearn | WorkloadKind::RlRollout => {
            if request.job.replay_trace_ids.is_empty() && request.replay_traces.is_empty() {
                return Err(PlannerError::new(
                    "replay_required",
                    format!(
                        "workload {:?} requires replay traces for planning",
                        request.job.workload_kind
                    ),
                ));
            }
        }
        _ => {}
    }

    Ok(())
}

fn synchronization_strategy(
    request: &PlannerWorkloadRequest,
) -> Result<SynchronizationStrategy, PlannerError> {
    let strategy = match request.runtime_mode {
        RuntimeMode::SyncTrain => SynchronizationStrategy::StrictSynchronous,
        RuntimeMode::AsyncTrain => SynchronizationStrategy::AsynchronousDecoupled,
        RuntimeMode::ResilientEdge => SynchronizationStrategy::HybridBoundedStaleness,
        RuntimeMode::FitFirst | RuntimeMode::ThroughputFirst | RuntimeMode::LatencyFirst => {
            match request.job.workload_kind {
                WorkloadKind::SyncTrain => SynchronizationStrategy::StrictSynchronous,
                WorkloadKind::AsyncTrain | WorkloadKind::RlLearn => {
                    SynchronizationStrategy::AsynchronousDecoupled
                }
                _ => SynchronizationStrategy::HybridBoundedStaleness,
            }
        }
    };

    if strategy == SynchronizationStrategy::StrictSynchronous {
        let snapshot = request.topology_snapshot.as_ref().ok_or_else(|| {
            PlannerError::new(
                "missing_topology_snapshot",
                "sync planning requires a topology snapshot with stability and latency signals",
            )
        })?;

        if !snapshot.topology_stable {
            return Err(PlannerError::new(
                "topology_unstable",
                "sync planning rejected because the topology is not stable",
            ));
        }
        if snapshot.direct_connectivity_fraction < 0.95 {
            return Err(PlannerError::new(
                "insufficient_direct_connectivity",
                "sync planning requires direct connectivity across at least 95% of peers",
            ));
        }
        if let Some(latency_ms) = snapshot.max_peer_latency_ms {
            if latency_ms > 15 {
                return Err(PlannerError::new(
                    "peer_latency_too_high",
                    format!(
                        "sync planning requires max peer latency <= 15ms, observed {}ms",
                        latency_ms
                    ),
                ));
            }
        }
    }

    Ok(strategy)
}

fn recovery_strategy(
    request: &PlannerWorkloadRequest,
    synchronization_strategy: SynchronizationStrategy,
) -> RecoveryStrategy {
    match request.intent {
        PlannerIntent::RecoveryPlacement
            if synchronization_strategy == SynchronizationStrategy::StrictSynchronous =>
        {
            RecoveryStrategy::PauseAndEscalate
        }
        PlannerIntent::RecoveryPlacement
            if matches!(
                request.job.workload_kind,
                WorkloadKind::RlRollout | WorkloadKind::RlLearn | WorkloadKind::OnlineDpo
            ) =>
        {
            RecoveryStrategy::ReplayAndResume
        }
        PlannerIntent::RecoveryPlacement => RecoveryStrategy::ResumeFromCheckpoint,
        PlannerIntent::RefreshPlacement => RecoveryStrategy::ReplaceAndRebalance,
        PlannerIntent::InitialPlacement => RecoveryStrategy::ResumeFromCheckpoint,
    }
}

fn canonical_roles(request: &PlannerWorkloadRequest) -> Vec<RoleKind> {
    let mut roles = BTreeSet::new();
    for role in &request.job.required_roles {
        roles.insert(*role);
    }

    let inferred = match request.job.workload_kind {
        WorkloadKind::Sft | WorkloadKind::AdapterSft | WorkloadKind::AsyncTrain => {
            vec![
                RoleKind::Learner,
                RoleKind::DatasetCache,
                RoleKind::CheckpointStore,
            ]
        }
        WorkloadKind::Dpo | WorkloadKind::Orpo | WorkloadKind::Kto => vec![
            RoleKind::Learner,
            RoleKind::ReferenceModel,
            RoleKind::DatasetCache,
            RoleKind::CheckpointStore,
        ],
        WorkloadKind::OnlineDpo => vec![
            RoleKind::Learner,
            RoleKind::Actor,
            RoleKind::ReferenceModel,
            RoleKind::Verifier,
            RoleKind::DatasetCache,
            RoleKind::CheckpointStore,
        ],
        WorkloadKind::RewardModel => vec![
            RoleKind::Learner,
            RoleKind::DatasetCache,
            RoleKind::CheckpointStore,
        ],
        WorkloadKind::RlRollout => vec![
            RoleKind::Actor,
            RoleKind::ReferenceModel,
            RoleKind::RewardModel,
            RoleKind::Verifier,
            RoleKind::Aggregator,
            RoleKind::CheckpointStore,
        ],
        WorkloadKind::RlLearn => vec![
            RoleKind::Learner,
            RoleKind::Actor,
            RoleKind::ReferenceModel,
            RoleKind::RewardModel,
            RoleKind::Verifier,
            RoleKind::Aggregator,
            RoleKind::CheckpointStore,
        ],
        WorkloadKind::Evaluation => vec![
            RoleKind::Actor,
            RoleKind::Verifier,
            RoleKind::Aggregator,
            RoleKind::CheckpointStore,
        ],
        WorkloadKind::SyncTrain => vec![
            RoleKind::Learner,
            RoleKind::Aggregator,
            RoleKind::DatasetCache,
            RoleKind::CheckpointStore,
        ],
    };

    roles.extend(inferred);
    roles.into_iter().collect()
}

#[derive(Debug, Clone)]
struct DeviceInventory {
    by_class: BTreeMap<ProviderCompatibilityClass, Vec<PlannerDeviceMetadata>>,
}

impl DeviceInventory {
    fn from_request(request: &PlannerWorkloadRequest) -> Result<Self, PlannerError> {
        let mut by_class = BTreeMap::new();
        let mut seen = BTreeSet::new();

        for device in &request.device_metadata {
            if !seen.insert(device.device_id.clone()) {
                return Err(PlannerError::new(
                    "duplicate_device_id",
                    format!("device {} was provided more than once", device.device_id),
                ));
            }
            by_class
                .entry(device.backend_contract.compatibility_class)
                .or_insert_with(Vec::new)
                .push(device.clone());
        }

        for devices in by_class.values_mut() {
            devices.sort_by_key(|device| std::cmp::Reverse(device_sort_key(device)));
        }

        Ok(Self { by_class })
    }

    fn all_devices(&self) -> Vec<PlannerDeviceMetadata> {
        self.by_class.values().flatten().cloned().collect()
    }
}

fn device_sort_key(device: &PlannerDeviceMetadata) -> (u32, i64, i64, u32) {
    (
        device.assigned_capacity_units,
        scaled(device.throughput_multiplier),
        scaled(device.observed_tokens_per_second.unwrap_or(0.0)),
        u32::MAX - device.instability_score,
    )
}

fn scaled(value: f64) -> i64 {
    (value * 1_000.0) as i64
}

#[derive(Debug, Clone)]
struct PlannedIsland {
    island_id: String,
    workload_kind: WorkloadKind,
    compatibility_class: ProviderCompatibilityClass,
    island_class: ExecutionIslandClass,
    protocol_class: ExecutionProtocolClass,
    transport_tier: TransportCapabilityTier,
    roles: BTreeMap<RoleKind, Vec<PlannerDeviceMetadata>>,
}

impl PlannedIsland {
    fn into_plan(self) -> ExecutionIslandPlan {
        let role_group_ids = self
            .roles
            .keys()
            .map(|role| format!("group-{}-{}", self.island_id, role_slug(*role)))
            .collect::<Vec<_>>();
        let device_ids = self
            .roles
            .values()
            .flatten()
            .map(|device| device.device_id.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();

        ExecutionIslandPlan {
            execution_island_id: self.island_id,
            workload_kind: self.workload_kind,
            compatibility_class: self.compatibility_class,
            island_class: self.island_class,
            protocol_class: self.protocol_class,
            transport_tier: self.transport_tier,
            role_group_ids,
            device_ids,
        }
    }
}

fn form_islands(
    request: &PlannerWorkloadRequest,
    inventory: &DeviceInventory,
    required_roles: &[RoleKind],
) -> Result<Vec<PlannedIsland>, PlannerError> {
    let sync_mode = matches!(
        synchronization_strategy(request)?,
        SynchronizationStrategy::StrictSynchronous
    );
    let mut islands = Vec::new();

    if sync_mode {
        let (class, devices) = select_sync_learner_pod(inventory, required_roles)?;
        let roles = required_roles
            .iter()
            .copied()
            .filter(|role| !matches!(role, RoleKind::CheckpointStore | RoleKind::DatasetCache))
            .map(|role| {
                Ok((
                    role,
                    eligible_devices_for_role(request, role, devices.clone())?,
                ))
            })
            .collect::<Result<BTreeMap<_, _>, PlannerError>>()?;

        islands.push(PlannedIsland {
            island_id: format!("island-{}-sync", request.job.job_id),
            workload_kind: request.job.workload_kind,
            compatibility_class: class,
            island_class: ExecutionIslandClass::ProviderHomogeneousFastPod,
            protocol_class: ExecutionProtocolClass::ProviderHomogeneousFastRing,
            transport_tier: TransportCapabilityTier::DirectPreferred,
            roles,
        });
        return Ok(islands);
    }

    let learner_roles = required_roles
        .iter()
        .copied()
        .filter(|role| is_learner_like(*role))
        .collect::<Vec<_>>();
    if !learner_roles.is_empty() {
        let (class, devices) =
            select_best_homogeneous_pool(inventory, &learner_roles, request, true)?;
        let roles = learner_roles
            .into_iter()
            .map(|role| {
                Ok((
                    role,
                    eligible_devices_for_role(request, role, devices.clone())?,
                ))
            })
            .collect::<Result<BTreeMap<_, _>, PlannerError>>()?;
        islands.push(PlannedIsland {
            island_id: format!("island-{}-core", request.job.job_id),
            workload_kind: request.job.workload_kind,
            compatibility_class: class,
            island_class: ExecutionIslandClass::ProviderHomogeneousFastPod,
            protocol_class: ExecutionProtocolClass::ProviderHomogeneousFastRing,
            transport_tier: TransportCapabilityTier::DirectPreferred,
            roles,
        });
    }

    let serving_roles = required_roles
        .iter()
        .copied()
        .filter(|role| is_serving_like(*role))
        .collect::<Vec<_>>();
    if !serving_roles.is_empty() {
        let devices =
            eligible_devices_for_role(request, serving_roles[0], inventory.all_devices())?;
        let compatibility_class = if devices
            .iter()
            .map(|device| device.backend_contract.compatibility_class)
            .collect::<BTreeSet<_>>()
            .len()
            > 1
        {
            ProviderCompatibilityClass::HeterogeneousPortable
        } else {
            devices[0].backend_contract.compatibility_class
        };
        let island_class =
            if compatibility_class == ProviderCompatibilityClass::HeterogeneousPortable {
                ExecutionIslandClass::ProviderHeterogeneousPortablePod
            } else {
                ExecutionIslandClass::ProviderHomogeneousFastPod
            };
        let protocol_class =
            if compatibility_class == ProviderCompatibilityClass::HeterogeneousPortable {
                ExecutionProtocolClass::ProviderHeterogeneousPortableRing
            } else {
                ExecutionProtocolClass::ProviderHomogeneousFastRing
            };
        let transport_tier = match request.runtime_mode {
            RuntimeMode::ResilientEdge => TransportCapabilityTier::RelayFallback,
            RuntimeMode::LatencyFirst => TransportCapabilityTier::DirectPreferred,
            _ => TransportCapabilityTier::DirectTcp,
        };
        let roles = serving_roles
            .into_iter()
            .map(|role| {
                let role_devices = eligible_devices_for_role(request, role, devices.clone())?;
                Ok((role, role_devices))
            })
            .collect::<Result<BTreeMap<_, _>, PlannerError>>()?;
        islands.push(PlannedIsland {
            island_id: format!("island-{}-serving", request.job.job_id),
            workload_kind: request.job.workload_kind,
            compatibility_class,
            island_class,
            protocol_class,
            transport_tier,
            roles,
        });
    }

    if islands.is_empty() {
        return Err(PlannerError::new(
            "no_execution_islands",
            "planner could not form any execution islands for the requested workload",
        ));
    }

    Ok(islands)
}

fn select_sync_learner_pod(
    inventory: &DeviceInventory,
    roles: &[RoleKind],
) -> Result<(ProviderCompatibilityClass, Vec<PlannerDeviceMetadata>), PlannerError> {
    let mut selected = None;
    for class in [
        ProviderCompatibilityClass::CudaFastPath,
        ProviderCompatibilityClass::RocmFastPath,
        ProviderCompatibilityClass::MpsFastPath,
    ] {
        if let Some(devices) = inventory.by_class.get(&class) {
            if devices.len() >= 2
                && roles
                    .iter()
                    .all(|role| devices_support_role(*role, devices))
            {
                selected = Some((class, devices.clone()));
                break;
            }
        }
    }

    selected.ok_or_else(|| {
        PlannerError::new(
            "sync_pool_unavailable",
            "sync planning requires at least two stable devices in one fast-path compatibility class",
        )
    })
}

fn select_best_homogeneous_pool(
    inventory: &DeviceInventory,
    roles: &[RoleKind],
    request: &PlannerWorkloadRequest,
    allow_singleton: bool,
) -> Result<(ProviderCompatibilityClass, Vec<PlannerDeviceMetadata>), PlannerError> {
    let min_devices = if allow_singleton { 1 } else { 2 };
    for class in [
        ProviderCompatibilityClass::CudaFastPath,
        ProviderCompatibilityClass::RocmFastPath,
        ProviderCompatibilityClass::MpsFastPath,
        ProviderCompatibilityClass::CpuPortable,
    ] {
        if let Some(devices) = inventory.by_class.get(&class) {
            if devices.len() >= min_devices
                && roles.iter().all(|role| {
                    devices_support_role_for_workload(
                        *role,
                        devices,
                        request.job.workload_kind,
                        request.runtime_mode,
                    )
                })
            {
                return Ok((class, devices.clone()));
            }
        }
    }

    Err(PlannerError::new(
        "no_homogeneous_pool",
        format!(
            "no provider-homogeneous pool can satisfy roles {:?} for workload {:?}",
            roles, request.job.workload_kind
        ),
    ))
}

fn assign_checkpoint_store_and_auxiliary_roles(
    request: &PlannerWorkloadRequest,
    inventory: &DeviceInventory,
    required_roles: &[RoleKind],
    islands: &mut [PlannedIsland],
) -> Result<(), PlannerError> {
    for role in required_roles {
        if matches!(role, RoleKind::CheckpointStore | RoleKind::DatasetCache) {
            let devices = eligible_devices_for_role(request, *role, inventory.all_devices())?;
            let island = islands.first_mut().ok_or_else(|| {
                PlannerError::new("missing_primary_island", "planner lost the primary island")
            })?;
            island.roles.insert(*role, devices);
        }
    }
    Ok(())
}

fn build_role_groups(
    request: &PlannerWorkloadRequest,
    model_family: &str,
    required_roles: &[RoleKind],
    islands: &[PlannedIsland],
    synchronization_strategy: SynchronizationStrategy,
) -> Result<Vec<RoleGroup>, PlannerError> {
    let mut groups = Vec::new();

    for island in islands {
        for role in required_roles {
            let Some(devices) = island.roles.get(role) else {
                continue;
            };

            let members = build_group_members(devices);
            let total_capacity_units = devices
                .iter()
                .map(|device| device.assigned_capacity_units)
                .sum::<u32>();

            let (protocol_class, island_class, transport_tier) = match synchronization_strategy {
                SynchronizationStrategy::StrictSynchronous => (
                    ExecutionProtocolClass::ProviderHomogeneousFastRing,
                    ExecutionIslandClass::ProviderHomogeneousFastPod,
                    TransportCapabilityTier::DirectPreferred,
                ),
                SynchronizationStrategy::AsynchronousDecoupled => (
                    island.protocol_class,
                    island.island_class,
                    island.transport_tier,
                ),
                SynchronizationStrategy::HybridBoundedStaleness => (
                    island.protocol_class,
                    island.island_class,
                    island.transport_tier,
                ),
            };

            groups.push(RoleGroup {
                group_id: format!("group-{}-{}", island.island_id, role_slug(*role)),
                execution_island_id: island.island_id.clone(),
                workload_kind: request.job.workload_kind,
                role: *role,
                model_family: model_family.to_string(),
                compatibility_class: island.compatibility_class,
                backend_contract_hash: devices
                    .first()
                    .map(|device| device.backend_contract.contract_hash.clone()),
                fast_path_eligible: devices
                    .iter()
                    .all(|device| device.backend_contract.fast_path_eligible),
                protocol_class,
                island_class,
                transport_tier,
                total_capacity_units,
                members,
                peer_punch_plans: Vec::new(),
            });
        }
    }

    if groups.is_empty() {
        return Err(PlannerError::new(
            "empty_role_groups",
            "planner could not materialize any role groups",
        ));
    }

    Ok(groups)
}

fn build_group_members(devices: &[PlannerDeviceMetadata]) -> Vec<ExecutionGroupMember> {
    let total_workers = devices.len() as u32;
    devices
        .iter()
        .enumerate()
        .map(|(index, device)| {
            let left = if index == 0 {
                devices.len().saturating_sub(1)
            } else {
                index - 1
            };
            let right = if devices.is_empty() {
                0
            } else {
                (index + 1) % devices.len()
            };

            ExecutionGroupMember {
                device_id: device.device_id.clone(),
                peer_id: format!("peer-{}", device.device_id),
                ring_position: index as u32,
                status: "planned".to_string(),
                contributed_memory: 0,
                artifact_shard: ArtifactShard {
                    artifact_family: "model_state".to_string(),
                    shard_key: format!(
                        "{}-shard-{}",
                        device.backend_contract.provider.as_str(),
                        index
                    ),
                    estimated_memory: device.assigned_capacity_units as u64 * 1024 * 1024 * 1024,
                },
                shard_worker_position: index as u32,
                shard_total_workers: total_workers,
                left_neighbor: devices[left].device_id.clone(),
                right_neighbor: devices[right].device_id.clone(),
                connectivity_state: None,
                listen_addrs: Vec::new(),
                direct_candidates: Vec::new(),
                assigned_capacity_units: device.assigned_capacity_units,
                backend_contract: device.backend_contract.clone(),
                supported_roles: supported_roles_for_contract(&device.backend_contract),
                throughput_multiplier: Some(device.throughput_multiplier),
                observed_tokens_per_second: device.observed_tokens_per_second,
                observed_deferred_ratio: device.observed_deferred_ratio,
                observed_fill_ratio: device.observed_fill_ratio,
                instability_score: Some(device.instability_score),
            }
        })
        .collect()
}

fn build_segments(request: &PlannerWorkloadRequest, role_groups: &[RoleGroup]) -> Vec<WorkSegment> {
    role_groups
        .iter()
        .map(|group| WorkSegment {
            segment_id: format!("segment-{}-{}", request.job.job_id, role_slug(group.role)),
            session_id: request.job.job_id.clone(),
            role_group_id: group.group_id.clone(),
            execution_island_id: group.execution_island_id.clone(),
            workload_kind: request.job.workload_kind,
            role: group.role,
            model_version_id: request.job.model_version_id.clone(),
            dataset_shard_ids: if consumes_datasets(group.role, request.job.workload_kind) {
                request.job.dataset_shard_ids.clone()
            } else {
                Vec::new()
            },
            replay_trace_ids: if consumes_replay(group.role, request.job.workload_kind) {
                request.job.replay_trace_ids.clone()
            } else {
                Vec::new()
            },
            participant_device_ids: group
                .members
                .iter()
                .map(|member| member.device_id.clone())
                .collect(),
        })
        .collect()
}

fn build_assignments(
    request: &PlannerWorkloadRequest,
    role_groups: &[RoleGroup],
    segments: &[WorkSegment],
) -> Result<Vec<RoleAssignment>, PlannerError> {
    let segment_by_role_group = segments
        .iter()
        .map(|segment| (segment.role_group_id.as_str(), segment))
        .collect::<HashMap<_, _>>();
    let mut assignments = Vec::new();

    for group in role_groups {
        let active_segment = segment_by_role_group
            .get(group.group_id.as_str())
            .ok_or_else(|| {
                PlannerError::new(
                    "missing_segment_for_group",
                    format!("role group {} is missing its work segment", group.group_id),
                )
            })?;
        for member in &group.members {
            assignments.push(RoleAssignment {
                assignment_id: format!("assignment-{}-{}", group.group_id, member.device_id),
                job_id: request.job.job_id.clone(),
                network_id: request.job.network_id.clone(),
                device_id: member.device_id.clone(),
                workload_kind: request.job.workload_kind,
                role: group.role,
                execution_plan: ExecutionPlan {
                    plan_id: format!("plan-{}", request.job.job_id),
                    runtime_mode: request.runtime_mode,
                    role_groups: role_groups.to_vec(),
                    auxiliary_groups: Vec::new(),
                    segments: segments.to_vec(),
                    initial_segment_id: segments
                        .first()
                        .map(|segment| segment.segment_id.clone())
                        .unwrap_or_default(),
                },
                active_segment: (*active_segment).clone(),
            });
        }
    }

    Ok(assignments)
}

fn build_role_group_workloads(
    request: &PlannerWorkloadRequest,
    role_groups: &[RoleGroup],
) -> Vec<RoleGroupWorkloadPlan> {
    role_groups
        .iter()
        .map(|group| RoleGroupWorkloadPlan {
            role_group_id: group.group_id.clone(),
            workload_kind: request.job.workload_kind,
            role: group.role,
            compatibility_class: group.compatibility_class,
            dataset_shard_ids: if consumes_datasets(group.role, request.job.workload_kind) {
                request.job.dataset_shard_ids.clone()
            } else {
                Vec::new()
            },
            replay_trace_ids: if consumes_replay(group.role, request.job.workload_kind) {
                request.job.replay_trace_ids.clone()
            } else {
                Vec::new()
            },
            checkpoint_ids: relevant_checkpoint_ids(request, group.role),
            candidate_device_ids: group
                .members
                .iter()
                .map(|member| member.device_id.clone())
                .collect(),
        })
        .collect()
}

fn build_dataset_locality(
    request: &PlannerWorkloadRequest,
    role_groups: &[RoleGroup],
) -> Result<Vec<DatasetLocalityPlan>, PlannerError> {
    let cache_group = role_groups
        .iter()
        .find(|group| group.role == RoleKind::DatasetCache);
    let learner_groups = role_groups
        .iter()
        .filter(|group| consumes_datasets(group.role, request.job.workload_kind))
        .collect::<Vec<_>>();
    let device_pool = cache_group
        .or_else(|| learner_groups.first().copied())
        .ok_or_else(|| {
            PlannerError::new(
                "dataset_consumers_missing",
                "planner found no dataset consumer groups",
            )
        })?;

    request
        .job
        .dataset_shard_ids
        .iter()
        .enumerate()
        .map(|(index, shard_id)| {
            let requirement = request
                .dataset_requirements
                .iter()
                .find(|requirement| requirement.dataset_shard_id == *shard_id);
            let target_device_ids = if let Some(preferred_device_id) =
                requirement.and_then(|requirement| requirement.preferred_device_id.clone())
            {
                if !device_pool
                    .members
                    .iter()
                    .any(|member| member.device_id == preferred_device_id)
                {
                    return Err(PlannerError::new(
                        "dataset_locality_unavailable",
                        format!(
                            "dataset shard {} prefers device {} which is not in an eligible dataset group",
                            shard_id, preferred_device_id
                        ),
                    ));
                }
                vec![preferred_device_id]
            } else if device_pool.members.is_empty() {
                Vec::new()
            } else {
                vec![device_pool.members[index % device_pool.members.len()].device_id.clone()]
            };

            Ok(DatasetLocalityPlan {
                dataset_shard_id: shard_id.clone(),
                locality_kind: requirement
                    .map(|requirement| requirement.locality_kind)
                    .unwrap_or(DataLocalityKind::PreferLocal),
                target_device_ids,
                consumer_role_group_ids: learner_groups
                    .iter()
                    .map(|group| group.group_id.clone())
                    .collect(),
            })
        })
        .collect()
}

fn build_replay_placement(
    request: &PlannerWorkloadRequest,
    role_groups: &[RoleGroup],
) -> Result<Vec<ReplayPlacementPlan>, PlannerError> {
    let consumer_groups = role_groups
        .iter()
        .filter(|group| consumes_replay(group.role, request.job.workload_kind))
        .collect::<Vec<_>>();

    if request.job.replay_trace_ids.is_empty() {
        return Ok(Vec::new());
    }
    let group = consumer_groups.first().ok_or_else(|| {
        PlannerError::new(
            "replay_consumers_missing",
            "planner found replay traces but no replay-capable role groups",
        )
    })?;

    request
        .job
        .replay_trace_ids
        .iter()
        .enumerate()
        .map(|(index, trace_id)| {
            let requirement = request
                .replay_requirements
                .iter()
                .find(|requirement| requirement.replay_trace_id == *trace_id);
            let target_device_ids = if let Some(preferred_device_id) =
                requirement.and_then(|requirement| requirement.preferred_device_id.clone())
            {
                if !group
                    .members
                    .iter()
                    .any(|member| member.device_id == preferred_device_id)
                {
                    return Err(PlannerError::new(
                        "replay_locality_unavailable",
                        format!(
                            "replay trace {} prefers device {} which is not in an eligible replay group",
                            trace_id, preferred_device_id
                        ),
                    ));
                }
                vec![preferred_device_id]
            } else {
                vec![group.members[index % group.members.len()].device_id.clone()]
            };

            Ok(ReplayPlacementPlan {
                replay_trace_id: trace_id.clone(),
                locality_kind: requirement
                    .map(|requirement| requirement.locality_kind)
                    .unwrap_or(DataLocalityKind::PortableRemote),
                target_device_ids,
                consumer_role_group_ids: consumer_groups
                    .iter()
                    .map(|consumer| consumer.group_id.clone())
                    .collect(),
            })
        })
        .collect()
}

fn build_checkpoint_publication(
    request: &PlannerWorkloadRequest,
    role_groups: &[RoleGroup],
) -> Result<Vec<CheckpointPublicationPlan>, PlannerError> {
    let mut plans = Vec::new();

    for requirement in &request.checkpoint_requirements {
        let group = role_groups
            .iter()
            .find(|group| group.role == requirement.role)
            .ok_or_else(|| {
                PlannerError::new(
                    "checkpoint_role_unavailable",
                    format!(
                        "checkpoint requirement for role {:?} cannot be satisfied by any role group",
                        requirement.role
                    ),
                )
            })?;
        let target_device_ids = if let Some(preferred_device_id) = &requirement.preferred_device_id
        {
            if !group
                .members
                .iter()
                .any(|member| member.device_id == *preferred_device_id)
            {
                return Err(PlannerError::new(
                    "checkpoint_locality_unavailable",
                    format!(
                        "checkpoint {} prefers device {} which is not present in role group {}",
                        requirement.checkpoint_id, preferred_device_id, group.group_id
                    ),
                ));
            }
            vec![preferred_device_id.clone()]
        } else {
            group
                .members
                .iter()
                .map(|member| member.device_id.clone())
                .collect()
        };
        plans.push(CheckpointPublicationPlan {
            checkpoint_id: requirement.checkpoint_id.clone(),
            role: requirement.role,
            target_device_ids,
            publication_uri: Some(format!(
                "zipml://checkpoints/{}/{}",
                request.job.job_id, requirement.checkpoint_id
            )),
        });
    }

    if plans.is_empty() {
        let learner_groups = role_groups
            .iter()
            .filter(|group| matches!(group.role, RoleKind::Learner | RoleKind::CheckpointStore))
            .collect::<Vec<_>>();
        for checkpoint in &request.prior_checkpoints {
            let target_device_ids = learner_groups
                .iter()
                .flat_map(|group| group.members.iter().map(|member| member.device_id.clone()))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();
            plans.push(CheckpointPublicationPlan {
                checkpoint_id: checkpoint.checkpoint_id.clone(),
                role: RoleKind::CheckpointStore,
                target_device_ids,
                publication_uri: Some(checkpoint.storage_uri.clone()),
            });
        }
    }

    Ok(plans)
}

fn build_optimizer_state_placement(
    request: &PlannerWorkloadRequest,
    role_groups: &[RoleGroup],
    synchronization_strategy: SynchronizationStrategy,
) -> Vec<OptimizerStatePlacementPlan> {
    role_groups
        .iter()
        .filter(|group| group.role == RoleKind::Learner)
        .map(|group| OptimizerStatePlacementPlan {
            role_group_id: group.group_id.clone(),
            checkpoint_ids: request
                .prior_checkpoints
                .iter()
                .filter(|checkpoint| checkpoint.job_id == request.job.job_id)
                .map(|checkpoint| checkpoint.checkpoint_id.clone())
                .collect(),
            target_device_ids: group
                .members
                .iter()
                .map(|member| member.device_id.clone())
                .collect(),
            synchronization_strategy,
        })
        .collect()
}

fn eligible_devices_for_role(
    request: &PlannerWorkloadRequest,
    role: RoleKind,
    devices: Vec<PlannerDeviceMetadata>,
) -> Result<Vec<PlannerDeviceMetadata>, PlannerError> {
    let eligible = devices
        .into_iter()
        .filter(|device| {
            device_supports_role_for_workload(
                &device.backend_contract,
                role,
                request.job.workload_kind,
                request.runtime_mode,
            )
        })
        .collect::<Vec<_>>();
    if eligible.is_empty() {
        return Err(PlannerError::new(
            "role_pool_unavailable",
            format!(
                "no eligible devices remain for role {:?} in workload {:?}",
                role, request.job.workload_kind
            ),
        ));
    }
    Ok(eligible)
}

fn devices_support_role(role: RoleKind, devices: &[PlannerDeviceMetadata]) -> bool {
    devices.iter().all(|device| {
        device_supports_role_for_workload(
            &device.backend_contract,
            role,
            WorkloadKind::SyncTrain,
            RuntimeMode::SyncTrain,
        )
    })
}

fn devices_support_role_for_workload(
    role: RoleKind,
    devices: &[PlannerDeviceMetadata],
    workload: WorkloadKind,
    runtime_mode: RuntimeMode,
) -> bool {
    devices.iter().all(|device| {
        device_supports_role_for_workload(&device.backend_contract, role, workload, runtime_mode)
    })
}

fn device_supports_role_for_workload(
    contract: &BackendContractDescriptor,
    role: RoleKind,
    workload: WorkloadKind,
    runtime_mode: RuntimeMode,
) -> bool {
    match role {
        RoleKind::Learner => match workload {
            WorkloadKind::Sft | WorkloadKind::AdapterSft | WorkloadKind::RewardModel => {
                contract.supports_adapter_sft
            }
            WorkloadKind::Dpo
            | WorkloadKind::Orpo
            | WorkloadKind::Kto
            | WorkloadKind::OnlineDpo => contract.supports_preference_optimization,
            WorkloadKind::RlLearn | WorkloadKind::AsyncTrain => contract.supports_learner_roles(),
            WorkloadKind::SyncTrain => {
                contract.supports_learner_roles()
                    && !matches!(
                        contract.compatibility_class,
                        ProviderCompatibilityClass::CpuPortable
                    )
            }
            WorkloadKind::RlRollout | WorkloadKind::Evaluation => false,
        },
        RoleKind::Actor | RoleKind::ReferenceModel | RoleKind::Environment => {
            contract.supports_rollout_inference
        }
        RoleKind::RewardModel | RoleKind::Verifier => contract.supports_reward_model_serving,
        RoleKind::Aggregator => match runtime_mode {
            RuntimeMode::SyncTrain => {
                contract.supports_checkpoint_handoff && contract.fast_path_eligible
            }
            _ => contract.supports_checkpoint_handoff,
        },
        RoleKind::CheckpointStore | RoleKind::DatasetCache => true,
    }
}

fn supported_roles_for_contract(contract: &BackendContractDescriptor) -> Vec<RoleKind> {
    let mut roles = vec![RoleKind::CheckpointStore, RoleKind::DatasetCache];
    if contract.supports_rollout_inference {
        roles.extend([
            RoleKind::Actor,
            RoleKind::ReferenceModel,
            RoleKind::Environment,
        ]);
    }
    if contract.supports_reward_model_serving {
        roles.extend([RoleKind::RewardModel, RoleKind::Verifier]);
    }
    if contract.supports_learner_roles() || contract.supports_adapter_sft {
        roles.extend([RoleKind::Learner, RoleKind::Aggregator]);
    }
    roles
}

fn is_learner_like(role: RoleKind) -> bool {
    matches!(role, RoleKind::Learner | RoleKind::Aggregator)
}

fn is_serving_like(role: RoleKind) -> bool {
    matches!(
        role,
        RoleKind::Actor
            | RoleKind::ReferenceModel
            | RoleKind::RewardModel
            | RoleKind::Verifier
            | RoleKind::Environment
    )
}

fn consumes_datasets(role: RoleKind, workload: WorkloadKind) -> bool {
    match workload {
        WorkloadKind::RlRollout => matches!(role, RoleKind::DatasetCache),
        WorkloadKind::RlLearn => matches!(role, RoleKind::Learner | RoleKind::DatasetCache),
        _ => matches!(
            role,
            RoleKind::Learner | RoleKind::DatasetCache | RoleKind::Verifier
        ),
    }
}

fn consumes_replay(role: RoleKind, workload: WorkloadKind) -> bool {
    match workload {
        WorkloadKind::RlLearn => matches!(role, RoleKind::Learner | RoleKind::Aggregator),
        WorkloadKind::RlRollout => matches!(role, RoleKind::Actor | RoleKind::Aggregator),
        WorkloadKind::OnlineDpo => matches!(role, RoleKind::Learner | RoleKind::Verifier),
        _ => false,
    }
}

fn relevant_checkpoint_ids(request: &PlannerWorkloadRequest, role: RoleKind) -> Vec<String> {
    match role {
        RoleKind::Learner | RoleKind::CheckpointStore | RoleKind::Aggregator => request
            .prior_checkpoints
            .iter()
            .filter(|checkpoint| checkpoint.job_id == request.job.job_id)
            .map(|checkpoint| checkpoint.checkpoint_id.clone())
            .collect(),
        _ => Vec::new(),
    }
}

fn role_slug(role: RoleKind) -> &'static str {
    match role {
        RoleKind::Learner => "learner",
        RoleKind::Actor => "actor",
        RoleKind::ReferenceModel => "reference",
        RoleKind::RewardModel => "reward",
        RoleKind::Verifier => "verifier",
        RoleKind::Environment => "environment",
        RoleKind::Aggregator => "aggregator",
        RoleKind::CheckpointStore => "checkpoint-store",
        RoleKind::DatasetCache => "dataset-cache",
    }
}
