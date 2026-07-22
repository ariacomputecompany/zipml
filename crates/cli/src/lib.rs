use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command as ProcessCommand;

use anyhow::{anyhow, bail, Context, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use shared::{
    EvaluationResult, FailoverDecision, GateEnforcement, GateStatus, ListNetworksResponse,
    NetworkSchedulerStatusResponse, ObservabilityCoverageManifest, PendingStateTransferStatus,
    PlannerWorkloadResponse, ReleaseReadinessReport, ReplayTrace, RoleAssignment, RoleGroupStatus,
    SubmitWorkRequest, TopologyResponse, TrainerWorkerHealth, TrainerWorkerMetricsRecord,
    TrainerWorkerTerminalState, TrainerWorkerTerminalStatus, TrainingJob, VerificationRunRecord,
    WorkJobStatusResponse, WorkSessionMetadata, WorkerHeartbeat, WorkerLogStatusResponse,
    WorkerRuntimeStatusResponse,
};
use time::format_description::well_known::Rfc3339;
use time::{Duration, OffsetDateTime};
use worker::{
    default_training_artifact_root, TrainingAssignmentLaunchOutcome,
    TrainingAssignmentLaunchRequest, WorkerRuntimeHost,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Text,
    Json,
}

impl OutputFormat {
    pub fn is_json(self) -> bool {
        matches!(self, Self::Json)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoleHealthSnapshot {
    #[serde(default)]
    pub role_groups: Vec<RoleGroupStatus>,
    #[serde(default)]
    pub sessions: Vec<WorkSessionMetadata>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecoverySnapshot {
    pub decision: FailoverDecision,
    #[serde(default)]
    pub events: Vec<shared::RecoveryEventStatus>,
    #[serde(default)]
    pub pending_transfers: Vec<PendingStateTransferStatus>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorSnapshot {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub networks: Option<ListNetworksResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub topology: Option<TopologyResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<NetworkSchedulerStatusResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role_health: Option<RoleHealthSnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery: Option<RecoverySnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventHistoryItemSnapshot {
    pub event_id: i64,
    pub network_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<shared::RoleKind>,
    pub event_kind: String,
    pub detail: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AckAssignmentMutation {
    pub device_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseLeaseMutation {
    pub device_id: String,
    pub network_id: String,
    pub session_id: String,
    pub segment_id: String,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingAssignmentLaunchConfig {
    pub assignment_id: String,
    pub lease_id: String,
    pub worker_id: String,
    pub project_root: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_root: Option<PathBuf>,
    pub python_module: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub python_path: Option<PathBuf>,
    pub poll_interval_ms: u64,
    pub heartbeat_ttl_ms: u64,
    pub restart_policy: shared::RestartPolicy,
    pub capacity_units: u32,
    pub frozen_lockfile: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingAssignmentLaunchReport {
    pub assignment_id: String,
    pub lease_id: String,
    pub worker_id: String,
    pub job_id: String,
    pub session_id: String,
    pub network_id: String,
    pub outcome: TrainingAssignmentLaunchOutcome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingAssignmentRuntimeReconcileReport {
    pub assignment_id: String,
    pub lease_id: String,
    pub worker_id: String,
    pub worker_status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heartbeat: Option<WorkerHeartbeat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub health: Option<TrainerWorkerHealth>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<TrainerWorkerMetricsRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub terminal_state: Option<TrainerWorkerTerminalState>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingAssignmentShutdownReport {
    pub assignment_id: String,
    pub lease_id: String,
    pub worker_id: String,
    pub reconcile: TrainingAssignmentRuntimeReconcileReport,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PytorchVendorManifest {
    pub schema_version: String,
    pub name: String,
    pub source: String,
    pub tag: String,
    pub revision: String,
    pub source_root: PathBuf,
    pub runtime_policy: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PytorchRuntimeReport {
    pub source_root: PathBuf,
    pub source_exists: bool,
    pub source_revision: Option<String>,
    pub manifest_revision: String,
    pub runtime_root: PathBuf,
    pub site_packages: PathBuf,
    pub built_extension: bool,
    pub active: bool,
    pub torch_available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub torch_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub torch_imported_from: Option<String>,
    pub cuda_available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hip_version: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PytorchBuildReport {
    #[serde(flatten)]
    pub payload: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PytorchTrainerDepsReport {
    #[serde(flatten)]
    pub payload: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ItemList<T> {
    Items(Vec<T>),
    Wrapped { items: Vec<T> },
}

impl<T> ItemList<T> {
    pub fn into_items(self) -> Vec<T> {
        match self {
            Self::Items(items) => items,
            Self::Wrapped { items } => items,
        }
    }
}

pub fn load_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let payload =
        fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?;
    serde_json::from_str(&payload)
        .with_context(|| format!("failed to parse JSON from {}", path.display()))
}

pub fn emit_json<T: Serialize + ?Sized>(value: &T) -> Result<String> {
    serde_json::to_string_pretty(value).context("failed to serialize JSON")
}

pub fn inspect_pytorch_runtime(repo_root: &Path) -> Result<PytorchRuntimeReport> {
    let manifest_path = repo_root.join("vendor").join("pytorch-vendor.json");
    let manifest: PytorchVendorManifest = load_json(&manifest_path)?;
    let source_root = repo_root
        .join(&manifest.source_root)
        .canonicalize()
        .unwrap_or_else(|_| repo_root.join(&manifest.source_root));
    let runtime_root = repo_root.join(".zipml").join("pytorch-runtime");
    let site_packages = runtime_root.join("site-packages");
    let python: PythonTorchInspection = run_python_json(
        repo_root,
        &zipml_distribution_root()
            .join("scripts")
            .join("zipml-pytorch-runtime.py"),
        &[
            "--source-root".to_string(),
            source_root.to_string_lossy().into_owned(),
            "--runtime-root".to_string(),
            runtime_root.to_string_lossy().into_owned(),
            "--site-packages".to_string(),
            site_packages.to_string_lossy().into_owned(),
        ],
        "failed to inspect vendored PyTorch runtime",
    )?;
    Ok(PytorchRuntimeReport {
        source_exists: source_root.exists(),
        built_extension: python.built_extension,
        active: python.active,
        source_revision: source_revision(&source_root),
        source_root,
        runtime_root: python.runtime_root,
        site_packages: python.site_packages,
        manifest_revision: manifest.revision,
        torch_available: python.torch_available,
        torch_version: python.torch_version,
        torch_imported_from: python.torch_imported_from,
        cuda_available: python.cuda_available,
        hip_version: python.hip_version,
    })
}

pub fn build_pytorch_runtime(
    repo_root: &Path,
    provider: &str,
    jobs: Option<usize>,
) -> Result<PytorchBuildReport> {
    let mut args = vec![
        "--repo-root".to_string(),
        repo_root.to_string_lossy().into_owned(),
        "--provider".to_string(),
        provider.to_string(),
    ];
    if let Some(jobs) = jobs {
        args.push("--jobs".to_string());
        args.push(jobs.to_string());
    }
    let payload = run_python_json(
        repo_root,
        &zipml_distribution_root()
            .join("scripts")
            .join("zipml-pytorch-build.py"),
        &args,
        "failed to build vendored PyTorch runtime",
    )?;
    Ok(PytorchBuildReport { payload })
}

pub fn install_pytorch_trainer_deps(
    repo_root: &Path,
    with_quantized: bool,
) -> Result<PytorchTrainerDepsReport> {
    let mut args = vec![
        "--repo-root".to_string(),
        repo_root.to_string_lossy().into_owned(),
    ];
    if with_quantized {
        args.push("--with-quantized".to_string());
    }
    let payload = run_python_json(
        repo_root,
        &zipml_distribution_root()
            .join("scripts")
            .join("zipml-pytorch-trainer-deps.py"),
        &args,
        "failed to install vendored PyTorch trainer dependencies",
    )?;
    Ok(PytorchTrainerDepsReport { payload })
}

pub fn render_pytorch_runtime(
    report: &PytorchRuntimeReport,
    format: OutputFormat,
) -> Result<String> {
    if format.is_json() {
        return emit_json(report);
    }
    let mut out = String::new();
    writeln!(out, "pytorch runtime")?;
    writeln!(out, "- source_root={}", report.source_root.display())?;
    writeln!(out, "- source_exists={}", report.source_exists)?;
    writeln!(
        out,
        "- source_revision={}",
        report.source_revision.as_deref().unwrap_or("unknown")
    )?;
    writeln!(out, "- manifest_revision={}", report.manifest_revision)?;
    writeln!(out, "- runtime_root={}", report.runtime_root.display())?;
    writeln!(out, "- site_packages={}", report.site_packages.display())?;
    writeln!(out, "- built_extension={}", report.built_extension)?;
    writeln!(out, "- active={}", report.active)?;
    writeln!(out, "- torch_available={}", report.torch_available)?;
    if let Some(version) = &report.torch_version {
        writeln!(out, "- torch_version={version}")?;
    }
    if let Some(imported_from) = &report.torch_imported_from {
        writeln!(out, "- torch_imported_from={imported_from}")?;
    }
    writeln!(out, "- cuda_available={}", report.cuda_available)?;
    if let Some(hip_version) = &report.hip_version {
        writeln!(out, "- hip_version={hip_version}")?;
    }
    Ok(out)
}

pub fn render_pytorch_build(report: &PytorchBuildReport, format: OutputFormat) -> Result<String> {
    if format.is_json() {
        return emit_json(report);
    }
    let mut out = String::new();
    writeln!(out, "pytorch build")?;
    if let Some(provider) = report
        .payload
        .get("provider")
        .and_then(|value| value.as_str())
    {
        writeln!(out, "- provider={provider}")?;
    }
    if let Some(site_packages) = report
        .payload
        .get("sitePackages")
        .and_then(|value| value.as_str())
    {
        writeln!(out, "- site_packages={site_packages}")?;
    }
    if let Some(version) = report
        .payload
        .get("torch_version")
        .and_then(|value| value.as_str())
    {
        writeln!(out, "- torch_version={version}")?;
    }
    if let Some(imported_from) = report
        .payload
        .get("torch_imported_from")
        .and_then(|value| value.as_str())
    {
        writeln!(out, "- torch_imported_from={imported_from}")?;
    }
    Ok(out)
}

pub fn render_pytorch_trainer_deps(
    report: &PytorchTrainerDepsReport,
    format: OutputFormat,
) -> Result<String> {
    if format.is_json() {
        return emit_json(report);
    }
    let mut out = String::new();
    writeln!(out, "pytorch trainer deps")?;
    if let Some(site_packages) = report
        .payload
        .get("sitePackages")
        .and_then(|value| value.as_str())
    {
        writeln!(out, "- site_packages={site_packages}")?;
    }
    if let Some(version) = report
        .payload
        .get("transformers_version")
        .and_then(|value| value.as_str())
    {
        writeln!(out, "- transformers_version={version}")?;
    }
    if let Some(imported_from) = report
        .payload
        .get("transformers_imported_from")
        .and_then(|value| value.as_str())
    {
        writeln!(out, "- transformers_imported_from={imported_from}")?;
    }
    if let Some(version) = report
        .payload
        .get("torch_version")
        .and_then(|value| value.as_str())
    {
        writeln!(out, "- torch_version={version}")?;
    }
    Ok(out)
}

#[derive(Debug, Clone, Deserialize)]
struct PythonTorchInspection {
    #[serde(default)]
    runtime_root: PathBuf,
    #[serde(default)]
    site_packages: PathBuf,
    #[serde(default)]
    built_extension: bool,
    #[serde(default)]
    active: bool,
    #[serde(default)]
    torch_available: bool,
    #[serde(default)]
    torch_version: Option<String>,
    #[serde(default)]
    torch_imported_from: Option<String>,
    #[serde(default)]
    cuda_available: bool,
    #[serde(default)]
    hip_version: Option<String>,
}

fn run_python_json<T: DeserializeOwned>(
    repo_root: &Path,
    script: &Path,
    args: &[String],
    error_context: &str,
) -> Result<T> {
    let output = ProcessCommand::new("python3")
        .arg(script)
        .args(args)
        .current_dir(repo_root)
        .env("PYTHONPATH", zipml_distribution_root().join("python"))
        .output()
        .with_context(|| error_context.to_string())?;
    if !output.status.success() {
        bail!(
            "{}: {}",
            error_context,
            String::from_utf8_lossy(&output.stderr)
        );
    }
    serde_json::from_slice(&output.stdout).with_context(|| {
        format!(
            "failed to parse JSON from {}: {}",
            script.display(),
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

fn zipml_distribution_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|path| path.parent())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn source_revision(source_root: &Path) -> Option<String> {
    let revision_file = source_root.join("ZIPML_VENDOR_REVISION");
    let value = fs::read_to_string(revision_file).ok()?.trim().to_string();
    if value.is_empty() {
        None
    } else {
        Some(value)
    }
}

pub fn launch_training_assignment(
    control_plane: &control_plane::ControlPlane,
    host: &mut WorkerRuntimeHost,
    config: TrainingAssignmentLaunchConfig,
) -> Result<TrainingAssignmentLaunchReport> {
    let bundle = control_plane
        .training_assignment_bundle(&config.assignment_id, &config.lease_id)
        .with_context(|| {
            format!(
                "failed to load training assignment bundle for assignment {} lease {}",
                config.assignment_id, config.lease_id
            )
        })?;
    let artifact_root = config.artifact_root.clone().unwrap_or_else(|| {
        default_training_artifact_root(host.home(), &bundle.job, &config.worker_id)
    });
    let request = TrainingAssignmentLaunchRequest::from_bundle(
        bundle,
        config.worker_id.clone(),
        config.project_root,
        artifact_root,
        config.python_module,
        config.python_path,
        config.poll_interval_ms,
        config.heartbeat_ttl_ms,
        config.restart_policy,
        config.capacity_units,
        config.frozen_lockfile,
    );

    match host.start_training_assignment(request) {
        Ok(outcome) => {
            control_plane
                .record_training_assignment_launch_started(
                    &config.assignment_id,
                    &config.lease_id,
                    &config.worker_id,
                )
                .context("failed to persist training assignment launch start")?;
            let bundle = control_plane
                .training_assignment_bundle(&config.assignment_id, &config.lease_id)?;
            if let TrainingAssignmentLaunchOutcome::ExternalWorker { record, .. } = &outcome {
                debug_assert_eq!(record.network_id, bundle.job.network_id);
            }
            Ok(TrainingAssignmentLaunchReport {
                assignment_id: config.assignment_id,
                lease_id: config.lease_id,
                worker_id: config.worker_id,
                job_id: bundle.job.job_id.clone(),
                session_id: bundle.lease.session.session_id,
                network_id: bundle.job.network_id,
                outcome,
            })
        }
        Err(error) => {
            let error_message = error.to_string();
            control_plane
                .record_training_assignment_launch_failed(
                    &config.assignment_id,
                    &config.lease_id,
                    &error_message,
                )
                .context("failed to persist training assignment launch failure")?;
            Err(error).context("failed to start training assignment")
        }
    }
}

pub fn reconcile_training_assignment_runtime(
    control_plane: &control_plane::ControlPlane,
    host: &mut WorkerRuntimeHost,
    assignment_id: &str,
    lease_id: &str,
    worker_id: &str,
) -> Result<TrainingAssignmentRuntimeReconcileReport> {
    let worker_record = host
        .worker_record(worker_id)
        .cloned()
        .ok_or_else(|| anyhow!("unknown worker {worker_id}"))?;
    let worker_spec = host
        .worker_spec(worker_id)
        .cloned()
        .ok_or_else(|| anyhow!("missing worker spec for {worker_id}"))?;
    let node_id = host.node_identity().node_id.clone();
    let heartbeat = read_optional_json::<WorkerHeartbeat>(
        host.home()
            .worker_heartbeat_path(&node_id, worker_id)
            .as_path(),
    )?;
    let health = read_optional_json::<TrainerWorkerHealth>(
        host.home()
            .worker_health_path(&node_id, worker_id)
            .as_path(),
    )?;
    let metrics = read_optional_json::<TrainerWorkerMetricsRecord>(
        host.home()
            .worker_metrics_path(&node_id, worker_id)
            .as_path(),
    )?;
    let terminal_state = host
        .trainer_terminal_state(worker_id)
        .context("failed to read trainer terminal state")?;

    if let Some(heartbeat) = &heartbeat {
        let lease_expires_at =
            extend_timestamp(&heartbeat.observed_at, worker_spec.heartbeat_ttl_ms)
                .context("failed to compute lease expiration from heartbeat")?;
        control_plane
            .record_training_assignment_runtime_heartbeat(
                assignment_id,
                lease_id,
                &heartbeat.observed_at,
                &lease_expires_at,
            )
            .context("failed to persist training runtime heartbeat")?;
    }

    if let Some(metrics) = &metrics {
        control_plane
            .record_training_assignment_runtime_progress(
                assignment_id,
                lease_id,
                &metrics.published_at,
                metric_u32(&metrics.metrics, "processed_items"),
                metric_u64(&metrics.metrics, "execution_time_ms"),
                metric_output(&metrics.metrics).as_deref(),
            )
            .context("failed to persist training runtime progress")?;
    }

    if let Some(terminal_state) = &terminal_state {
        match terminal_state.status {
            TrainerWorkerTerminalStatus::Completed => control_plane
                .record_training_assignment_runtime_completed(
                    assignment_id,
                    lease_id,
                    &terminal_state.observed_at,
                    terminal_state.message.as_deref(),
                )
                .context("failed to persist training runtime completion")?,
            TrainerWorkerTerminalStatus::Failed => control_plane
                .record_training_assignment_runtime_failed(
                    assignment_id,
                    lease_id,
                    &terminal_state.observed_at,
                    terminal_state
                        .error
                        .as_deref()
                        .or(terminal_state.message.as_deref())
                        .unwrap_or("trainer worker failed"),
                )
                .context("failed to persist training runtime failure")?,
        }
    } else if matches!(
        worker_record.status,
        shared::WorkerProcessStatus::Exited | shared::WorkerProcessStatus::Failed
    ) {
        control_plane
            .record_training_assignment_runtime_failed(
                assignment_id,
                lease_id,
                worker_record
                    .last_exit_at
                    .as_deref()
                    .or(worker_record.last_started_at.as_deref())
                    .unwrap_or("1970-01-01T00:00:00Z"),
                worker_record
                    .last_error
                    .as_deref()
                    .unwrap_or("trainer worker exited without terminal state"),
            )
            .context("failed to persist unexpected worker exit")?;
    }

    Ok(TrainingAssignmentRuntimeReconcileReport {
        assignment_id: assignment_id.to_string(),
        lease_id: lease_id.to_string(),
        worker_id: worker_id.to_string(),
        worker_status: format!("{:?}", worker_record.status),
        heartbeat,
        health,
        metrics,
        terminal_state,
    })
}

pub fn shutdown_training_assignment_runtime(
    control_plane: &control_plane::ControlPlane,
    host: &mut WorkerRuntimeHost,
    assignment_id: &str,
    lease_id: &str,
    worker_id: &str,
    timeout: std::time::Duration,
) -> Result<TrainingAssignmentShutdownReport> {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match host.trainer_health(worker_id, std::time::Duration::from_millis(250)) {
            Ok(_) => break,
            Err(_) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(error) => {
                return Err(error)
                    .context("trainer worker did not become rpc-ready before shutdown");
            }
        }
    }
    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
    host.shutdown_trainer_worker(worker_id, remaining)
        .context("failed to send trainer shutdown rpc")?;
    loop {
        let reconcile = reconcile_training_assignment_runtime(
            control_plane,
            host,
            assignment_id,
            lease_id,
            worker_id,
        )?;
        if reconcile.terminal_state.is_some() {
            return Ok(TrainingAssignmentShutdownReport {
                assignment_id: assignment_id.to_string(),
                lease_id: lease_id.to_string(),
                worker_id: worker_id.to_string(),
                reconcile,
            });
        }
        if std::time::Instant::now() >= deadline {
            return Err(anyhow!(
                "trainer worker {worker_id} did not publish terminal state before timeout"
            ));
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

fn extend_timestamp(timestamp: &str, ttl_ms: u64) -> Result<String> {
    let observed = OffsetDateTime::parse(timestamp, &Rfc3339)
        .with_context(|| format!("failed to parse RFC3339 timestamp {timestamp}"))?;
    observed
        .checked_add(Duration::milliseconds(ttl_ms as i64))
        .ok_or_else(|| anyhow!("failed to add heartbeat ttl to {timestamp}"))?
        .format(&Rfc3339)
        .context("failed to format extended RFC3339 timestamp")
}

fn read_optional_json<T: DeserializeOwned>(path: &Path) -> Result<Option<T>> {
    if !path.exists() {
        return Ok(None);
    }
    load_json(path).map(Some)
}

fn metric_u32(metrics: &serde_json::Value, key: &str) -> Option<u32> {
    metrics
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
}

fn metric_u64(metrics: &serde_json::Value, key: &str) -> Option<u64> {
    metrics.get(key).and_then(serde_json::Value::as_u64)
}

fn metric_output(metrics: &serde_json::Value) -> Option<String> {
    metrics.get("output").map(|value| match value {
        serde_json::Value::String(text) => text.clone(),
        _ => value.to_string(),
    })
}

pub fn render_networks(response: &ListNetworksResponse, format: OutputFormat) -> Result<String> {
    if format.is_json() {
        return emit_json(response);
    }

    let mut out = String::new();
    writeln!(&mut out, "networks: {}", response.networks.len())?;
    for network in &response.networks {
        writeln!(
            &mut out,
            "- {} ({}) owner={} created={} preferred_path={:?}",
            network.name,
            network.network_id,
            network.owner_user_id,
            network.created_at,
            network.connectivity.preferred_path
        )?;
    }
    Ok(out)
}

pub fn render_topology(response: &TopologyResponse, format: OutputFormat) -> Result<String> {
    if format.is_json() {
        return emit_json(response);
    }

    let mut out = String::new();
    writeln!(
        &mut out,
        "workers: {} topology_stable={}",
        response.workers.len(),
        response.topology_stable
    )?;
    for worker in &response.workers {
        writeln!(
            &mut out,
            "- {} peer={} status={} memory={} roles={} shard={} ring={}/{}",
            worker.device_id,
            worker.peer_id,
            worker.status,
            worker.contributed_memory,
            join_display(&worker.supported_roles),
            worker.shard.shard_key,
            worker.shard_worker_position + 1,
            worker.shard_total_workers
        )?;
    }
    if !response.peer_punch_plans.is_empty() {
        writeln!(
            &mut out,
            "peer_punch_plans: {}",
            response.peer_punch_plans.len()
        )?;
    }
    Ok(out)
}

pub fn render_planner_status(
    response: &PlannerWorkloadResponse,
    format: OutputFormat,
) -> Result<String> {
    if format.is_json() {
        return emit_json(response);
    }

    let mut out = String::new();
    writeln!(
        &mut out,
        "planner: success={} plan={} runtime_mode={:?}",
        response.success, response.plan.plan_id, response.plan.runtime_mode
    )?;
    writeln!(
        &mut out,
        "role_groups={} assignments={} segments={} dataset_locality={} replay_placement={} checkpoint_publication={}",
        response.role_groups.len(),
        response.assignments.len(),
        response.segments.len(),
        response.dataset_locality.len(),
        response.replay_placement.len(),
        response.checkpoint_publication.len()
    )?;
    for workload in &response.role_group_workloads {
        writeln!(
            &mut out,
            "- group={} role={:?} workload={:?} compatibility={:?} candidates={} datasets={} replays={} checkpoints={}",
            workload.role_group_id,
            workload.role,
            workload.workload_kind,
            workload.compatibility_class,
            workload.candidate_device_ids.len(),
            workload.dataset_shard_ids.len(),
            workload.replay_trace_ids.len(),
            workload.checkpoint_ids.len()
        )?;
    }
    Ok(out)
}

pub fn render_scheduler_status(
    response: &NetworkSchedulerStatusResponse,
    format: OutputFormat,
) -> Result<String> {
    if format.is_json() {
        return emit_json(response);
    }

    let mut out = String::new();
    writeln!(
        &mut out,
        "scheduler: network={} ready={} blockers={}",
        response.network_id,
        response.readiness.ready,
        if response.readiness.blockers.is_empty() {
            "none".to_string()
        } else {
            response.readiness.blockers.join("; ")
        }
    )?;
    writeln!(
        &mut out,
        "jobs={} queue_depth={} runnable={} blocked={} leased={} active={}",
        response.jobs.len(),
        response.metrics.work_queue_depth,
        response.metrics.runnable_work_items,
        response.metrics.blocked_work_items,
        response.metrics.leased_work_items,
        response.metrics.active_work_items
    )?;
    writeln!(
        &mut out,
        "state_transfers={} active_transfers={} recovery_events={} recovery_failures={}",
        response.metrics.state_transfer_count,
        response.metrics.active_state_transfer_count,
        response.metrics.recent_recovery_event_count,
        response.metrics.recent_recovery_failure_count
    )?;
    for item in response.work_queue.iter().take(10) {
        writeln!(
            &mut out,
            "- session={} segment={} group={} status={} blocked_reason={} owner={}",
            item.session_id,
            item.segment_id,
            item.role_group_id,
            item.status,
            item.blocked_reason.as_deref().unwrap_or("none"),
            item.lease_owner_device_id.as_deref().unwrap_or("unleased")
        )?;
    }
    for group in response.role_groups.iter().take(10) {
        writeln!(
            &mut out,
            "- role_group={} role={:?} members={} fast_path={} engine={} paused={} resumed={} model_sync_phase={}",
            group.group_id,
            group.role,
            group.member_count,
            group.fast_path_eligible,
            group.rollout_engine
                .as_ref()
                .map(|engine| engine.engine_id.as_str())
                .unwrap_or("none"),
            group.rollout_engine
                .as_ref()
                .map(|engine| engine.paused_request_count)
                .unwrap_or(0),
            group.rollout_engine
                .as_ref()
                .map(|engine| engine.resumed_request_count)
                .unwrap_or(0),
            group.rollout_engine
                .as_ref()
                .and_then(|engine| engine.model_sync.as_ref().map(|status| status.phase))
                .map(|phase| format!("{phase:?}"))
                .unwrap_or_else(|| "none".to_string())
        )?;
    }
    Ok(out)
}

pub fn render_role_health(snapshot: &RoleHealthSnapshot, format: OutputFormat) -> Result<String> {
    if format.is_json() {
        return emit_json(snapshot);
    }

    let mut out = String::new();
    writeln!(
        &mut out,
        "role_groups={} sessions={}",
        snapshot.role_groups.len(),
        snapshot.sessions.len()
    )?;
    for group in &snapshot.role_groups {
        writeln!(
            &mut out,
            "- group={} role={:?} workload={:?} members={} transport={:?} fast_path={} active={} blocked={}",
            group.group_id,
            group.role,
            group.workload_kind,
            group.member_count,
            group.transport_tier,
            group.fast_path_eligible,
            group.workload.as_ref().map(|v| v.active_work_items).unwrap_or(0),
            group.workload.as_ref().map(|v| v.blocked_work_items).unwrap_or(0)
        )?;
    }
    for session in &snapshot.sessions {
        writeln!(
            &mut out,
            "- session={} role={:?} status={} owner={} policy={:?} last_error={}",
            session.session_id,
            session.role,
            session.status,
            session.state_owner_device_id,
            session.state_transfer_policy,
            session.last_error.as_deref().unwrap_or("none")
        )?;
    }
    Ok(out)
}

pub fn render_recovery(snapshot: &RecoverySnapshot, format: OutputFormat) -> Result<String> {
    if format.is_json() {
        return emit_json(snapshot);
    }

    let mut out = String::new();
    writeln!(
        &mut out,
        "recovery: state={:?} resume={:?} reason={}",
        snapshot.decision.recovery_state, snapshot.decision.resume.mode, snapshot.decision.reason
    )?;
    writeln!(
        &mut out,
        "replica_updates={} role_group_updates={} pending_transfers={} events={}",
        snapshot.decision.replica_updates.len(),
        snapshot.decision.role_group_updates.len(),
        snapshot.pending_transfers.len(),
        snapshot.events.len()
    )?;
    for transfer in snapshot.pending_transfers.iter().take(10) {
        writeln!(
            &mut out,
            "- transfer={} status={} source={} target={} payload_available={}",
            transfer.transfer_id,
            transfer.status,
            transfer.source_device_id,
            transfer.target_device_id,
            transfer.payload_available
        )?;
    }
    Ok(out)
}

pub fn render_worker_runtime_status(
    response: &WorkerRuntimeStatusResponse,
    format: OutputFormat,
) -> Result<String> {
    if format.is_json() {
        return emit_json(response);
    }

    let mut out = String::new();
    writeln!(
        &mut out,
        "worker_runtime: network={} node={} install={} machine={} home={} workers={} observed_at={}",
        response.network_id,
        response.node.node_id,
        response.node.install_id,
        response.node.machine_name,
        response.node.runtime_home.display(),
        response.workers.len(),
        response.observed_at
    )?;
    writeln!(
        &mut out,
        "transport: queued_items={} queued_bytes={} inflight={} dropped={} backpressure={:.2}",
        response.transport.queued_items,
        response.transport.queued_bytes,
        response.transport.inflight_items,
        response.transport.dropped_items,
        response.transport.backpressure_ratio
    )?;
    writeln!(
        &mut out,
        "learner_drain: kind={:?} paused_workers={} reason={}",
        response.learner_drain.kind,
        response.learner_drain.paused_worker_ids.len(),
        response.learner_drain.reason.as_deref().unwrap_or("none")
    )?;
    for worker in &response.workers {
        writeln!(
            &mut out,
            "- worker={} role={:?} workload={:?} status={:?} pid={} restarts={} generation={} version={} protocol={} heartbeat={} error={}",
            worker.worker_id,
            worker.role,
            worker.workload_kind,
            worker.status,
            worker
                .pid
                .map(|pid| pid.to_string())
                .unwrap_or_else(|| "none".to_string()),
            worker.restart_count,
            worker.runtime_generation,
            worker.runtime_version,
            worker
                .trainer_protocol
                .map(|protocol| format!("{protocol:?}"))
                .unwrap_or_else(|| "none".to_string()),
            worker.last_heartbeat_at.as_deref().unwrap_or("none"),
            worker.last_error.as_deref().unwrap_or("none")
        )?;
    }
    Ok(out)
}

pub fn render_worker_log_status(
    response: &WorkerLogStatusResponse,
    format: OutputFormat,
) -> Result<String> {
    if format.is_json() {
        return emit_json(response);
    }

    let mut out = String::new();
    writeln!(
        &mut out,
        "worker_log: node={} worker={} role={:?} status={:?} next_offset={} observed_at={}",
        response.node_id,
        response.worker.worker_id,
        response.worker.role,
        response.worker.status,
        response.log.next_offset,
        response.observed_at
    )?;
    writeln!(&mut out, "{}", response.log.chunk)?;
    Ok(out)
}

pub fn render_role_assignment(assignment: &RoleAssignment, format: OutputFormat) -> Result<String> {
    if format.is_json() {
        return emit_json(assignment);
    }

    let mut out = String::new();
    writeln!(
        &mut out,
        "assignment: {} device={} role={:?} workload={:?} segment={} plan={}",
        assignment.assignment_id,
        assignment.device_id,
        assignment.role,
        assignment.workload_kind,
        assignment.active_segment.segment_id,
        assignment.execution_plan.plan_id
    )?;
    Ok(out)
}

pub fn render_job_status(response: &WorkJobStatusResponse, format: OutputFormat) -> Result<String> {
    if format.is_json() {
        return emit_json(response);
    }

    let mut out = String::new();
    writeln!(
        &mut out,
        "job: {} network={} workload={:?} status={} processed={} exec_ms={}",
        response.job_id,
        response.network_id,
        response.workload_kind,
        response.status,
        response.processed_items,
        response.execution_time_ms
    )?;
    writeln!(
        &mut out,
        "assignments={} active_segment={} error={}",
        response.assignments.len(),
        response.active_segment_id.as_deref().unwrap_or("none"),
        response.error.as_deref().unwrap_or("none")
    )?;
    for assignment in &response.assignments {
        writeln!(
            &mut out,
            "- device={} ring={} status={} capacity={} failure={}",
            assignment.device_id,
            assignment.ring_position,
            assignment.status,
            assignment.assigned_capacity_units,
            assignment.failure_reason.as_deref().unwrap_or("none")
        )?;
    }
    if let Some(session) = &response.session {
        writeln!(
            &mut out,
            "session={} state_owner={} transfer_policy={:?} checkpoint_device={}",
            session.session_id,
            session.state_owner_device_id,
            session.state_transfer_policy,
            session
                .state_checkpoint_device_id
                .as_deref()
                .unwrap_or("none")
        )?;
        if let Some(engine) = &session.rollout_engine {
            writeln!(
                &mut out,
                "rollout_engine={} backend={} sync_phase={} weight_label={} paused={} resumed={} regions={}",
                engine.engine_id,
                engine.backend,
                engine
                    .model_sync
                    .as_ref()
                    .map(|status| format!("{:?}", status.phase))
                    .unwrap_or_else(|| "none".to_string()),
                engine
                    .model_sync
                    .as_ref()
                    .and_then(|status| status.active_weight_version_label.as_deref())
                    .unwrap_or("none"),
                engine.paused_request_count,
                engine.resumed_request_count,
                engine.memory_regions.len()
            )?;
        }
    }
    if let Some(telemetry) = &response.job_telemetry {
        writeln!(
            &mut out,
            "job_telemetry: version_skew={} replay_lag={} checkpoint_backlog={} recovery_inflight={} scheduler_blocked={} replans={} tokens_per_second={}",
            telemetry.version_skew_count,
            telemetry.replay_lag_items,
            telemetry.checkpoint_backlog_count,
            telemetry.recovery_inflight_count,
            telemetry.scheduler_blocked_count,
            telemetry.planner_replan_count,
            telemetry
                .tokens_per_second
                .map(|value| format!("{value:.2}"))
                .unwrap_or_else(|| "none".to_string())
        )?;
    }
    if let Some(transport) = &response.transport_telemetry {
        writeln!(
            &mut out,
            "transport: queue_depth={} dropped={} throttled={} bytes_in_flight={}",
            transport.queue_depth,
            transport.dropped_payload_count,
            transport.throttled_payload_count,
            transport.bytes_in_flight
        )?;
    }
    if let Some(checkpoint) = &response.checkpoint_telemetry {
        writeln!(
            &mut out,
            "checkpoint: published={} failed={} fallback_transfers={} restore_failures={}",
            checkpoint.published_checkpoint_count,
            checkpoint.failed_checkpoint_count,
            checkpoint.fallback_transfer_count,
            checkpoint.restore_failure_count
        )?;
    }
    if let Some(recovery) = &response.recovery_telemetry {
        writeln!(
            &mut out,
            "recovery: inflight={} failed={} cooldowns={} recent_role_loss={}",
            recovery.inflight_recoveries,
            recovery.failed_recoveries,
            recovery.cooldown_count,
            recovery.recent_role_loss_count
        )?;
    }
    render_structured_events(&mut out, &response.observability_events)?;
    Ok(out)
}

pub fn render_training_job(job: &TrainingJob, format: OutputFormat) -> Result<String> {
    if format.is_json() {
        return emit_json(job);
    }

    let mut out = String::new();
    writeln!(
        &mut out,
        "job: {} network={} workload={:?} status={} model={} adapter={}",
        job.job_id,
        job.network_id,
        job.workload_kind,
        job.status,
        job.model_version_id,
        job.adapter_version_id.as_deref().unwrap_or("none")
    )?;
    writeln!(
        &mut out,
        "datasets={} replays={} required_roles={} global_batch={} micro_batch={} grad_accum={}",
        job.dataset_shard_ids.len(),
        job.replay_trace_ids.len(),
        join_display(&job.required_roles),
        job.target_global_batch_size,
        job.target_micro_batch_size,
        job.gradient_accumulation_steps
    )?;
    Ok(out)
}

pub fn render_checkpoints<T: Serialize + CheckpointView>(
    checkpoints: &[T],
    format: OutputFormat,
) -> Result<String> {
    if format.is_json() {
        return emit_json(checkpoints);
    }

    let mut out = String::new();
    writeln!(&mut out, "checkpoints: {}", checkpoints.len())?;
    for checkpoint in checkpoints {
        writeln!(
            &mut out,
            "- {} job={} model={} step={} samples={} size={} uri={}",
            checkpoint.checkpoint_id(),
            checkpoint.job_id(),
            checkpoint.model_version_id(),
            checkpoint.step(),
            checkpoint.global_sample_count(),
            checkpoint.size_bytes(),
            checkpoint.storage_uri()
        )?;
    }
    Ok(out)
}

pub fn render_replays(replays: &[ReplayTrace], format: OutputFormat) -> Result<String> {
    if format.is_json() {
        return emit_json(replays);
    }

    let mut out = String::new();
    writeln!(&mut out, "replays: {}", replays.len())?;
    for replay in replays {
        writeln!(
            &mut out,
            "- {} job={} session={} samples={} tokens={} uri={}",
            replay.replay_trace_id,
            replay.job_id,
            replay.rollout_session_id,
            replay.sample_count,
            replay.token_count,
            replay.storage_uri
        )?;
    }
    Ok(out)
}

pub fn render_evals(results: &[EvaluationResult], format: OutputFormat) -> Result<String> {
    if format.is_json() {
        return emit_json(results);
    }

    let mut out = String::new();
    writeln!(&mut out, "evals: {}", results.len())?;
    for result in results {
        writeln!(
            &mut out,
            "- {} job={} benchmark={} split={} metric={} value_micros={} samples={}",
            result.evaluation_result_id,
            result.job_id,
            result.benchmark,
            result.split,
            result.metric_name,
            result.metric_value_micros,
            result.sample_count
        )?;
    }
    Ok(out)
}

pub fn render_verification_runs(
    runs: &[VerificationRunRecord],
    format: OutputFormat,
) -> Result<String> {
    if format.is_json() {
        return emit_json(runs);
    }

    let mut out = String::new();
    writeln!(&mut out, "verification_runs: {}", runs.len())?;
    for run in runs {
        writeln!(
            &mut out,
            "- {} scenario={} workload={:?} runner={:?} status={:?} provider={:?} host_backed={} trace={} schema_breaks={} wrong_tool={} false_finish={}",
            run.run_id,
            run.scenario_id,
            run.workload_kind,
            run.runner_kind,
            run.status,
            run.provider_shape,
            run.host_backed,
            run.trace_record_path.as_deref().unwrap_or("none"),
            run.metrics.schema_break_count.unwrap_or_default(),
            run.metrics.wrong_tool_count.unwrap_or_default(),
            run.metrics.false_finish_count.unwrap_or_default()
        )?;
    }
    Ok(out)
}

pub fn render_release_readiness(
    report: &ReleaseReadinessReport,
    format: OutputFormat,
) -> Result<String> {
    if format.is_json() {
        return emit_json(report);
    }

    let mut out = String::new();
    writeln!(
        &mut out,
        "release_gate: status={:?} stage={:?} workload={}",
        report.status,
        report.release_stage,
        report
            .workload_kind
            .map(|kind| format!("{kind:?}"))
            .unwrap_or_else(|| "all".to_string())
    )?;
    for gate in &report.gate_results {
        writeln!(
            &mut out,
            "- gate={:?} enforcement={:?} status={:?} runs={} detail={}",
            gate.gate,
            gate.enforcement,
            gate.status,
            gate.verification_run_ids.len(),
            gate.detail
        )?;
    }
    Ok(out)
}

pub fn render_rollout_live_readiness(
    report: &RolloutLiveReadinessReport,
    format: OutputFormat,
) -> Result<String> {
    if format.is_json() {
        return emit_json(report);
    }

    let mut out = String::new();
    writeln!(
        &mut out,
        "rollout_live_readiness: ready={} worker={} status={} runtime_family={:?}",
        report.ready,
        report.runtime_health.worker_id,
        report.runtime_health.status,
        report.runtime_health.runtime_family
    )?;
    if let Some(execution) = &report.runtime_health.execution {
        writeln!(
            &mut out,
            "execution: mode={} synthetic={} device_kind={} device_id={} precision={} model_sync_phase={} active_weight_version_label={} failure_mode={}",
            execution.mode,
            execution.synthetic,
            execution.device_kind.as_deref().unwrap_or("none"),
            execution.device_id.as_deref().unwrap_or("none"),
            execution.precision.as_deref().unwrap_or("none"),
            execution
                .model_sync
                .as_ref()
                .map(|status| format!("{:?}", status.phase))
                .unwrap_or_else(|| "none".to_string()),
            execution
                .model_sync
                .as_ref()
                .and_then(|status| status.active_weight_version_label.as_deref())
                .unwrap_or("none"),
            execution.failure_mode.as_deref().unwrap_or("none")
        )?;
        if let Some(asset_validation) = &execution.asset_validation {
            writeln!(
                &mut out,
                "asset_validation: validated={} manifest_identity={} failure_mode={}",
                asset_validation.validated,
                asset_validation
                    .manifest_identity
                    .as_deref()
                    .unwrap_or("none"),
                asset_validation.failure_mode.as_deref().unwrap_or("none")
            )?;
        }
    }
    writeln!(
        &mut out,
        "verification: status={:?} stage={:?} workload={}",
        report.verification.status,
        report.verification.release_stage,
        report
            .verification
            .workload_kind
            .map(|kind| format!("{kind:?}"))
            .unwrap_or_else(|| "all".to_string())
    )?;
    for blocker in &report.blockers {
        writeln!(&mut out, "- {}", blocker)?;
    }
    Ok(out)
}

pub fn render_doctor(snapshot: &DoctorSnapshot, format: OutputFormat) -> Result<(String, bool)> {
    let findings = doctor_findings(snapshot);
    if format.is_json() {
        return Ok((emit_json(&findings)?, findings.ready));
    }

    let mut out = String::new();
    writeln!(&mut out, "doctor: ready={}", findings.ready)?;
    for finding in &findings.findings {
        writeln!(&mut out, "- {}", finding)?;
    }
    Ok((out, findings.ready))
}

pub fn render_job_scheduler_status(
    response: &shared::JobSchedulerStatusResponse,
    format: OutputFormat,
) -> Result<String> {
    if format.is_json() {
        return emit_json(response);
    }

    let mut out = String::new();
    writeln!(
        &mut out,
        "job_debug: {} network={} workload={:?} status={} processed={} updated_at={}",
        response.job_id,
        response.network_id,
        response.workload_kind,
        response.status,
        response.processed_items,
        response.updated_at
    )?;
    writeln!(
        &mut out,
        "readiness: ready={} blockers={}",
        response.readiness.ready,
        if response.readiness.blockers.is_empty() {
            "none".to_string()
        } else {
            response.readiness.blockers.join("; ")
        }
    )?;
    writeln!(
        &mut out,
        "scheduler_metrics: queue_depth={} runnable={} blocked={} leased={} active={} transfer_blocked={} recovery_failures={}",
        response.metrics.work_queue_depth,
        response.metrics.runnable_work_items,
        response.metrics.blocked_work_items,
        response.metrics.leased_work_items,
        response.metrics.active_work_items,
        response.metrics.blocked_on_transfer_items,
        response.metrics.recent_recovery_failure_count
    )?;
    if let Some(job) = &response.job_telemetry {
        writeln!(
            &mut out,
            "job_telemetry: version_skew={} replay_lag={} checkpoint_backlog={} scheduler_blocked={} replans={}",
            job.version_skew_count,
            job.replay_lag_items,
            job.checkpoint_backlog_count,
            job.scheduler_blocked_count,
            job.planner_replan_count
        )?;
    }
    for item in response.work_queue.iter().take(10) {
        writeln!(
            &mut out,
            "- work_queue session={} segment={} group={} status={} blocked_reason={} lease_owner={}",
            item.session_id,
            item.segment_id,
            item.role_group_id,
            item.status,
            item.blocked_reason.as_deref().unwrap_or("none"),
            item.lease_owner_device_id.as_deref().unwrap_or("unleased")
        )?;
    }
    for group in response.role_groups.iter().take(10) {
        writeln!(
            &mut out,
            "- role_group={} role={:?} members={} active={} blocked={} provider_rejections={} rollout_engine={}",
            group.group_id,
            group.role,
            group.member_count,
            group.workload.as_ref().map(|v| v.active_work_items).unwrap_or(0),
            group.workload.as_ref().map(|v| v.blocked_work_items).unwrap_or(0),
            group.provider_telemetry.as_ref().map(|v| v.rejection_count).unwrap_or(0),
            group
                .rollout_engine
                .as_ref()
                .map(|engine| engine.engine_id.as_str())
                .unwrap_or("none")
        )?;
    }
    for event in response.recovery_events.iter().take(10) {
        writeln!(
            &mut out,
            "- recovery_event id={} role={:?} kind={} reason={} observed_at={}",
            event.event_id,
            event.role,
            event.event_kind,
            event.reason.as_deref().unwrap_or("none"),
            event.observed_at
        )?;
    }
    for event in response.scheduler_events.iter().take(10) {
        writeln!(
            &mut out,
            "- scheduler_event id={} kind={} detail={} created_at={}",
            event.event_id,
            event.event_kind,
            event.detail.as_deref().unwrap_or("none"),
            event.created_at
        )?;
    }
    render_structured_events(&mut out, &response.observability_events)?;
    Ok(out)
}

pub fn render_event_history(
    events: &[EventHistoryItemSnapshot],
    format: OutputFormat,
) -> Result<String> {
    if format.is_json() {
        return emit_json(events);
    }

    let mut out = String::new();
    writeln!(&mut out, "events: {}", events.len())?;
    for event in events {
        writeln!(
            &mut out,
            "- #{} {} kind={} job={} session={} device={} role={} detail={}",
            event.event_id,
            event.created_at,
            event.event_kind,
            event.job_id.as_deref().unwrap_or("none"),
            event.session_id.as_deref().unwrap_or("none"),
            event.device_id.as_deref().unwrap_or("none"),
            event
                .role
                .map(|role| format!("{role:?}"))
                .unwrap_or_else(|| "none".to_string()),
            event.detail
        )?;
    }
    Ok(out)
}

pub fn render_observability_manifest(
    manifest: &ObservabilityCoverageManifest,
    format: OutputFormat,
) -> Result<String> {
    if format.is_json() {
        return emit_json(manifest);
    }

    let mut out = String::new();
    writeln!(
        &mut out,
        "observability_manifest: schema_version={} metrics={} required_events={} runbooks={}",
        manifest.schema_version,
        manifest.metrics.len(),
        manifest.required_event_names.len(),
        manifest.runbooks.len()
    )?;
    writeln!(
        &mut out,
        "blocked_reasons={}",
        manifest.blocked_reason_labels.join(",")
    )?;
    for requirement in &manifest.coverage_requirements {
        writeln!(
            &mut out,
            "- surface={} metrics={} events={}",
            requirement.surface,
            requirement.required_metrics.join(","),
            requirement.required_event_names.join(",")
        )?;
    }
    for runbook in &manifest.runbooks {
        writeln!(
            &mut out,
            "- runbook={} slug={} failure_classes={:?} path={}",
            runbook.title, runbook.slug, runbook.failure_classes, runbook.path
        )?;
    }
    Ok(out)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorFindings {
    pub ready: bool,
    #[serde(default)]
    pub findings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RolloutLiveReadinessReport {
    pub ready: bool,
    #[serde(default)]
    pub blockers: Vec<String>,
    pub runtime_health: TrainerWorkerHealth,
    pub verification: ReleaseReadinessReport,
}

pub fn doctor_findings(snapshot: &DoctorSnapshot) -> DoctorFindings {
    let mut findings = Vec::new();

    if let Some(networks) = &snapshot.networks {
        if networks.networks.is_empty() {
            findings.push("no networks are registered".to_string());
        }
    }

    if let Some(topology) = &snapshot.topology {
        if !topology.topology_stable {
            findings.push("topology is not stable".to_string());
        }
        if topology
            .workers
            .iter()
            .any(|worker| worker.status != "ready")
        {
            findings.push("one or more workers are not ready".to_string());
        }
    }

    if let Some(scheduler) = &snapshot.scheduler {
        if !scheduler.readiness.ready {
            findings.extend(
                scheduler
                    .readiness
                    .blockers
                    .iter()
                    .map(|blocker| format!("scheduler blocker: {blocker}")),
            );
        }
        if scheduler.metrics.blocked_work_items > 0 {
            findings.push(format!(
                "scheduler has {} blocked work items",
                scheduler.metrics.blocked_work_items
            ));
        }
        if scheduler.metrics.recent_recovery_failure_count > 0 {
            findings.push(format!(
                "scheduler recorded {} recent recovery failures",
                scheduler.metrics.recent_recovery_failure_count
            ));
        }
    }

    if let Some(role_health) = &snapshot.role_health {
        for session in &role_health.sessions {
            if let Some(error) = &session.last_error {
                findings.push(format!(
                    "session {} reports last_error={}",
                    session.session_id, error
                ));
            }
        }
    }

    if let Some(recovery) = &snapshot.recovery {
        if !recovery.pending_transfers.is_empty() {
            findings.push(format!(
                "recovery has {} pending state transfers",
                recovery.pending_transfers.len()
            ));
        }
        if recovery
            .events
            .iter()
            .any(|event| event.event_kind.contains("fail"))
        {
            findings.push("recovery event stream contains failures".to_string());
        }
    }

    DoctorFindings {
        ready: findings.is_empty(),
        findings,
    }
}

pub fn evaluate_rollout_live_readiness(
    runtime_health: TrainerWorkerHealth,
    verification: ReleaseReadinessReport,
) -> RolloutLiveReadinessReport {
    let mut blockers = Vec::new();

    if runtime_health.status != "ready" {
        blockers.push(format!(
            "worker health status must be ready, got {}",
            runtime_health.status
        ));
    }
    if runtime_health.runtime_family != shared::RuntimeFamily::Rollout {
        blockers.push(format!(
            "worker runtime_family must be rollout, got {:?}",
            runtime_health.runtime_family
        ));
    }
    if runtime_health.framework != shared::TrainerWorkerFramework::Pytorch {
        blockers.push(format!(
            "worker framework must be pytorch, got {:?}",
            runtime_health.framework
        ));
    }
    if runtime_health.capabilities.process_model
        != shared::TrainerWorkerProcessModel::SeparateSupervisedProcess
    {
        blockers.push(format!(
            "worker process_model must be separate_supervised_process, got {:?}",
            runtime_health.capabilities.process_model
        ));
    }
    if !runtime_health
        .capabilities
        .supported_runtime_families
        .contains(&shared::RuntimeFamily::Rollout)
    {
        blockers.push(
            "worker capabilities must advertise rollout support in supported_runtime_families"
                .to_string(),
        );
    }
    if !runtime_health.capabilities.supports_generation {
        blockers.push("worker capabilities must advertise generation support".to_string());
    }

    let execution = runtime_health.execution.as_ref();
    match execution {
        Some(execution) => {
            if execution.mode != "live" {
                blockers.push(format!(
                    "execution mode must be live for the first v0 staged rollout, got {}",
                    execution.mode
                ));
            }
            if execution.synthetic {
                blockers.push(
                    "synthetic execution backend is not allowed for the first v0 staged rollout"
                        .to_string(),
                );
            }
            if execution.device_kind.as_deref().unwrap_or("").is_empty() {
                blockers.push("execution device_kind must be visible to operators".to_string());
            }
            if execution.device_id.as_deref().unwrap_or("").is_empty() {
                blockers.push("execution device_id must be visible to operators".to_string());
            }
            if execution.precision.as_deref().unwrap_or("").is_empty() {
                blockers.push("execution precision must be visible to operators".to_string());
            }
            if execution
                .model_sync
                .as_ref()
                .and_then(|status| status.active_weight_version_label.as_deref())
                .unwrap_or("")
                .is_empty()
            {
                blockers.push(
                    "active_weight_version_label must be visible before the first v0 staged rollout"
                        .to_string(),
                );
            }
            if let Some(failure_mode) = execution.failure_mode.as_deref() {
                if !failure_mode.is_empty() {
                    blockers.push(format!(
                        "execution surface reports failure_mode={failure_mode}"
                    ));
                }
            }
            match execution.asset_validation.as_ref() {
                Some(asset_validation) => {
                    if !asset_validation.validated {
                        blockers.push("startup asset validation must pass".to_string());
                    }
                    if asset_validation
                        .manifest_identity
                        .as_deref()
                        .unwrap_or("")
                        .is_empty()
                    {
                        blockers.push(
                            "startup asset validation must expose manifest identity".to_string(),
                        );
                    }
                    if let Some(failure_mode) = asset_validation.failure_mode.as_deref() {
                        if !failure_mode.is_empty() {
                            blockers.push(format!(
                                "asset validation reports failure_mode={failure_mode}"
                            ));
                        }
                    }
                }
                None => blockers.push(
                    "startup asset validation must be present in worker health".to_string(),
                ),
            }
        }
        None => blockers.push(
            "execution surface must be present in rollout worker health for the first v0 staged rollout"
                .to_string(),
        ),
    }

    if runtime_health.rollout_runtime.is_none() {
        blockers.push("rollout runtime snapshot must be present in worker health".to_string());
    }

    if verification.status != GateStatus::Passing {
        blockers.push(format!(
            "release readiness verification must be passing, got {:?}",
            verification.status
        ));
    }
    for gate in &verification.gate_results {
        if gate.enforcement == GateEnforcement::Required && gate.status != GateStatus::Passing {
            blockers.push(format!(
                "required gate {:?} is {:?}: {}",
                gate.gate, gate.status, gate.detail
            ));
        }
    }

    RolloutLiveReadinessReport {
        ready: blockers.is_empty(),
        blockers,
        runtime_health,
        verification,
    }
}

pub fn require_confirm(confirm: bool, action: &str) -> Result<()> {
    if !confirm {
        bail!("{action} requires --confirm to avoid accidental mutation payload generation");
    }
    Ok(())
}

pub fn build_submit_request(
    confirm: bool,
    request: SubmitWorkRequest,
    format: OutputFormat,
) -> Result<String> {
    require_confirm(confirm, "submit-job")?;
    if !format.is_json() {
        return Err(anyhow!("submit-job must use --format json"));
    }
    emit_json(&request)
}

pub fn build_release_request(
    confirm: bool,
    request: ReleaseLeaseMutation,
    format: OutputFormat,
) -> Result<String> {
    require_confirm(confirm, "release-lease")?;
    if !format.is_json() {
        return Err(anyhow!("release-lease must use --format json"));
    }
    emit_json(&request)
}

pub fn build_ack_request(
    confirm: bool,
    request: AckAssignmentMutation,
    format: OutputFormat,
) -> Result<String> {
    require_confirm(confirm, "ack-assignment")?;
    if !format.is_json() {
        return Err(anyhow!("ack-assignment must use --format json"));
    }
    emit_json(&request)
}

pub trait CheckpointView {
    fn checkpoint_id(&self) -> &str;
    fn job_id(&self) -> &str;
    fn model_version_id(&self) -> &str;
    fn step(&self) -> u64;
    fn global_sample_count(&self) -> u64;
    fn size_bytes(&self) -> u64;
    fn storage_uri(&self) -> &str;
}

impl CheckpointView for shared::CheckpointRecord {
    fn checkpoint_id(&self) -> &str {
        &self.checkpoint_id
    }
    fn job_id(&self) -> &str {
        &self.job_id
    }
    fn model_version_id(&self) -> &str {
        &self.model_version_id
    }
    fn step(&self) -> u64 {
        self.step
    }
    fn global_sample_count(&self) -> u64 {
        self.global_sample_count
    }
    fn size_bytes(&self) -> u64 {
        self.size_bytes
    }
    fn storage_uri(&self) -> &str {
        &self.storage_uri
    }
}

fn join_display<T: std::fmt::Debug>(items: &[T]) -> String {
    if items.is_empty() {
        return "none".to_string();
    }
    items
        .iter()
        .map(|item| format!("{item:?}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn render_structured_events(out: &mut String, events: &[shared::StructuredEvent]) -> Result<()> {
    for event in events.iter().take(10) {
        writeln!(
            out,
            "- event={} severity={:?} category={:?} observed_at={} job={} session={} device={} checkpoint={} replay={}",
            event.event_name,
            event.severity,
            event.category,
            event.observed_at,
            event.job_id.as_deref().unwrap_or("none"),
            event.session_id.as_deref().unwrap_or("none"),
            event.device_id.as_deref().unwrap_or("none"),
            event.checkpoint_id.as_deref().unwrap_or("none"),
            event.replay_trace_id.as_deref().unwrap_or("none")
        )?;
    }
    Ok(())
}
