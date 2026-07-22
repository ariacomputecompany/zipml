use std::path::PathBuf;

use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand, ValueEnum};
use cli::{
    build_ack_request, build_release_request, build_submit_request, load_json, render_checkpoints,
    render_doctor, render_evals, render_event_history, render_job_scheduler_status,
    render_job_status, render_networks, render_observability_manifest, render_planner_status,
    render_pytorch_build, render_pytorch_runtime, render_pytorch_trainer_deps, render_recovery,
    render_release_readiness, render_replays, render_role_assignment, render_role_health,
    render_rollout_live_readiness, render_scheduler_status, render_topology, render_training_job,
    render_verification_runs, render_worker_log_status, render_worker_runtime_status,
    AckAssignmentMutation, DoctorSnapshot, EventHistoryItemSnapshot, ItemList, OutputFormat,
    RecoverySnapshot, ReleaseLeaseMutation, RoleHealthSnapshot,
};
use control_plane::ControlPlane;
use shared::{
    canonical_observability_manifest, canonical_release_readiness_policy,
    canonical_scenario_matrix, evaluate_release_readiness, CheckpointRecord, EvaluationResult,
    JobSchedulerStatusResponse, ListNetworksResponse, NetworkSchedulerStatusResponse,
    PlannerWorkloadResponse, ReplayTrace, RoleAssignment, RoleKind, SubmitWorkRequest,
    TopologyResponse, TrainerWorkerHealth, TrainingJob, VerificationRunRecord,
    WorkJobStatusResponse, WorkSessionMetadata, WorkerLogStatusResponse,
    WorkerRuntimeStatusResponse, WorkloadKind,
};
use worker::{read_persisted_worker_logs, read_persisted_worker_runtime_status, RuntimeHome};

#[derive(Parser)]
#[command(
    name = "zipml",
    version,
    about = "Operator CLI for zipml production runtimes"
)]
struct Cli {
    #[arg(long, global = true, value_enum, default_value = "text")]
    format: CliOutputFormat,
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliOutputFormat {
    Text,
    Json,
}

impl From<CliOutputFormat> for OutputFormat {
    fn from(value: CliOutputFormat) -> Self {
        match value {
            CliOutputFormat::Text => Self::Text,
            CliOutputFormat::Json => Self::Json,
        }
    }
}

#[derive(Subcommand)]
enum Command {
    Device(DeviceCommand),
    Pool(PoolCommand),
    Role(RoleCommand),
    Job(JobCommand),
    Checkpoint(CheckpointCommand),
    Replay(ReplayCommand),
    Eval(EvalCommand),
    Verify(VerifyCommand),
    Status(StatusCommand),
    Inspect(InspectCommand),
    Doctor(DoctorCommand),
    Mutate(MutateCommand),
    Pytorch(PytorchCommand),
}

#[derive(Clone, Copy, ValueEnum)]
enum CliWorkloadKind {
    AdapterSft,
    Dpo,
    RlRollout,
    RlLearn,
}

impl From<CliWorkloadKind> for WorkloadKind {
    fn from(value: CliWorkloadKind) -> Self {
        match value {
            CliWorkloadKind::AdapterSft => Self::AdapterSft,
            CliWorkloadKind::Dpo => Self::Dpo,
            CliWorkloadKind::RlRollout => Self::RlRollout,
            CliWorkloadKind::RlLearn => Self::RlLearn,
        }
    }
}

#[derive(Parser)]
struct DeviceCommand {
    #[command(subcommand)]
    command: DeviceSubcommand,
}

#[derive(Subcommand)]
enum DeviceSubcommand {
    Topology { input: PathBuf },
}

#[derive(Parser)]
struct PoolCommand {
    #[command(subcommand)]
    command: PoolSubcommand,
}

#[derive(Subcommand)]
enum PoolSubcommand {
    Networks { input: PathBuf },
}

#[derive(Parser)]
struct RoleCommand {
    #[command(subcommand)]
    command: RoleSubcommand,
}

#[derive(Subcommand)]
enum RoleSubcommand {
    Assignment { input: PathBuf },
    Health { input: PathBuf },
}

#[derive(Parser)]
struct JobCommand {
    #[command(subcommand)]
    command: JobSubcommand,
}

#[derive(Subcommand)]
enum JobSubcommand {
    Show { input: PathBuf },
    Status { input: PathBuf },
}

#[derive(Parser)]
struct CheckpointCommand {
    #[command(subcommand)]
    command: CheckpointSubcommand,
}

#[derive(Subcommand)]
enum CheckpointSubcommand {
    List { input: PathBuf },
}

#[derive(Parser)]
struct ReplayCommand {
    #[command(subcommand)]
    command: ReplaySubcommand,
}

#[derive(Subcommand)]
enum ReplaySubcommand {
    List { input: PathBuf },
}

#[derive(Parser)]
struct EvalCommand {
    #[command(subcommand)]
    command: EvalSubcommand,
}

#[derive(Subcommand)]
enum EvalSubcommand {
    List { input: PathBuf },
}

#[derive(Parser)]
struct VerifyCommand {
    #[command(subcommand)]
    command: VerifySubcommand,
}

#[derive(Subcommand)]
enum VerifySubcommand {
    Matrix,
    Policy,
    Runs {
        input: PathBuf,
    },
    ReleaseGate {
        input: PathBuf,
        #[arg(long)]
        workload: Option<CliWorkloadKind>,
        #[arg(long, default_value = "cli-release-gate")]
        report_id: String,
        #[arg(long, default_value = "2026-07-02T00:00:00Z")]
        generated_at: String,
    },
    RolloutLiveGate {
        runs: PathBuf,
        #[arg(long)]
        health: PathBuf,
        #[arg(long, default_value = "cli-rollout-live-gate")]
        report_id: String,
        #[arg(long, default_value = "2026-07-02T00:00:00Z")]
        generated_at: String,
    },
}

#[derive(Parser)]
struct StatusCommand {
    #[command(subcommand)]
    command: StatusSubcommand,
}

#[derive(Subcommand)]
enum StatusSubcommand {
    Planner {
        input: PathBuf,
    },
    Scheduler {
        input: PathBuf,
    },
    RoleHealth {
        input: PathBuf,
    },
    Recovery {
        input: PathBuf,
    },
    WorkerRuntime {
        input: Option<PathBuf>,
        #[arg(long)]
        home: Option<PathBuf>,
        #[arg(long)]
        node_id: Option<String>,
        #[arg(long)]
        network_id: Option<String>,
    },
}

#[derive(Parser)]
struct InspectCommand {
    #[command(subcommand)]
    command: InspectSubcommand,
}

#[derive(Subcommand)]
enum InspectSubcommand {
    Manifest,
    Events {
        input: Option<PathBuf>,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        network_id: Option<String>,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        job_id: Option<String>,
        #[arg(long)]
        session_id: Option<String>,
        #[arg(long)]
        device_id: Option<String>,
        #[arg(long)]
        event_kind: Option<String>,
    },
    Scheduler {
        input: Option<PathBuf>,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        network_id: Option<String>,
    },
    Job {
        input: Option<PathBuf>,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        job_id: Option<String>,
    },
    WorkerLogs {
        input: Option<PathBuf>,
        #[arg(long)]
        home: Option<PathBuf>,
        #[arg(long)]
        node_id: Option<String>,
        #[arg(long)]
        network_id: Option<String>,
        #[arg(long)]
        worker_id: Option<String>,
        #[arg(long, default_value_t = 0)]
        offset: u64,
        #[arg(long, default_value_t = 4096)]
        max_bytes: usize,
    },
}

#[derive(Parser)]
struct DoctorCommand {
    input: Option<PathBuf>,
    #[arg(long)]
    db: Option<PathBuf>,
    #[arg(long)]
    network_id: Option<String>,
}

#[derive(Parser)]
struct MutateCommand {
    #[command(subcommand)]
    command: MutateSubcommand,
}

#[derive(Parser)]
struct PytorchCommand {
    #[command(subcommand)]
    command: PytorchSubcommand,
}

#[derive(Subcommand)]
enum PytorchSubcommand {
    Build {
        #[arg(long)]
        repo_root: Option<PathBuf>,
        #[arg(long, default_value = "auto")]
        provider: String,
        #[arg(long)]
        jobs: Option<usize>,
    },
    Runtime {
        #[arg(long)]
        repo_root: Option<PathBuf>,
    },
    TrainerDeps {
        #[arg(long)]
        repo_root: Option<PathBuf>,
        #[arg(long)]
        with_quantized: bool,
    },
}

#[derive(Subcommand)]
enum MutateSubcommand {
    SubmitJob {
        input: PathBuf,
        #[arg(long)]
        confirm: bool,
    },
    ReleaseLease {
        input: PathBuf,
        #[arg(long)]
        confirm: bool,
    },
    AckAssignment {
        input: PathBuf,
        #[arg(long)]
        confirm: bool,
    },
}

fn main() {
    if let Err(error) = run() {
        eprintln!("zipml: {error:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let format: OutputFormat = cli.format.into();

    let output = match cli.command {
        Command::Device(command) => match command.command {
            DeviceSubcommand::Topology { input } => {
                let payload: TopologyResponse = load_json(&input)?;
                render_topology(&payload, format)?
            }
        },
        Command::Pool(command) => match command.command {
            PoolSubcommand::Networks { input } => {
                let payload: ListNetworksResponse = load_json(&input)?;
                render_networks(&payload, format)?
            }
        },
        Command::Role(command) => match command.command {
            RoleSubcommand::Assignment { input } => {
                let payload: RoleAssignment = load_json(&input)?;
                render_role_assignment(&payload, format)?
            }
            RoleSubcommand::Health { input } => {
                let payload: RoleHealthSnapshot = load_json(&input)?;
                render_role_health(&payload, format)?
            }
        },
        Command::Job(command) => match command.command {
            JobSubcommand::Show { input } => {
                let payload: TrainingJob = load_json(&input)?;
                render_training_job(&payload, format)?
            }
            JobSubcommand::Status { input } => {
                let payload: WorkJobStatusResponse = load_json(&input)?;
                render_job_status(&payload, format)?
            }
        },
        Command::Checkpoint(command) => match command.command {
            CheckpointSubcommand::List { input } => {
                let payload: ItemList<CheckpointRecord> = load_json(&input)?;
                render_checkpoints(&payload.into_items(), format)?
            }
        },
        Command::Replay(command) => match command.command {
            ReplaySubcommand::List { input } => {
                let payload: ItemList<ReplayTrace> = load_json(&input)?;
                render_replays(&payload.into_items(), format)?
            }
        },
        Command::Eval(command) => match command.command {
            EvalSubcommand::List { input } => {
                let payload: ItemList<EvaluationResult> = load_json(&input)?;
                render_evals(&payload.into_items(), format)?
            }
        },
        Command::Verify(command) => match command.command {
            VerifySubcommand::Matrix => {
                let payload = canonical_scenario_matrix();
                cli::emit_json(&payload)?
            }
            VerifySubcommand::Policy => {
                let payload = canonical_release_readiness_policy();
                cli::emit_json(&payload)?
            }
            VerifySubcommand::Runs { input } => {
                let payload: ItemList<VerificationRunRecord> = load_json(&input)?;
                render_verification_runs(&payload.into_items(), format)?
            }
            VerifySubcommand::ReleaseGate {
                input,
                workload,
                report_id,
                generated_at,
            } => {
                let payload: ItemList<VerificationRunRecord> = load_json(&input)?;
                let matrix = canonical_scenario_matrix();
                let policy = canonical_release_readiness_policy();
                let report = evaluate_release_readiness(
                    &policy,
                    &matrix,
                    &payload.into_items(),
                    workload.map(Into::into),
                    report_id,
                    generated_at,
                );
                render_release_readiness(&report, format)?
            }
            VerifySubcommand::RolloutLiveGate {
                runs,
                health,
                report_id,
                generated_at,
            } => {
                let payload: ItemList<VerificationRunRecord> = load_json(&runs)?;
                let health_payload: TrainerWorkerHealth = load_json(&health)?;
                let matrix = canonical_scenario_matrix();
                let policy = canonical_release_readiness_policy();
                let verification = evaluate_release_readiness(
                    &policy,
                    &matrix,
                    &payload.into_items(),
                    Some(WorkloadKind::RlRollout),
                    report_id,
                    generated_at,
                );
                let report = cli::evaluate_rollout_live_readiness(health_payload, verification);
                render_rollout_live_readiness(&report, format)?
            }
        },
        Command::Status(command) => match command.command {
            StatusSubcommand::Planner { input } => {
                let payload: PlannerWorkloadResponse = load_json(&input)?;
                render_planner_status(&payload, format)?
            }
            StatusSubcommand::Scheduler { input } => {
                let payload: NetworkSchedulerStatusResponse = load_json(&input)?;
                render_scheduler_status(&payload, format)?
            }
            StatusSubcommand::RoleHealth { input } => {
                let payload: RoleHealthSnapshot = load_json(&input)?;
                render_role_health(&payload, format)?
            }
            StatusSubcommand::Recovery { input } => {
                let payload: RecoverySnapshot = load_json(&input)?;
                render_recovery(&payload, format)?
            }
            StatusSubcommand::WorkerRuntime {
                input,
                home,
                node_id,
                network_id,
            } => {
                let payload: WorkerRuntimeStatusResponse = match input {
                    Some(input) => load_json(&input)?,
                    None => {
                        let home = runtime_home_from_option(home)?;
                        let node_id = node_id.ok_or_else(|| {
                            anyhow!("status worker-runtime requires --node-id when using --home")
                        })?;
                        let network_id = network_id.ok_or_else(|| {
                            anyhow!("status worker-runtime requires --network-id when using --home")
                        })?;
                        read_persisted_worker_runtime_status(&home, &node_id, &network_id)?
                    }
                };
                render_worker_runtime_status(&payload, format)?
            }
        },
        Command::Inspect(command) => match command.command {
            InspectSubcommand::Manifest => {
                let payload = canonical_observability_manifest();
                render_observability_manifest(&payload, format)?
            }
            InspectSubcommand::Events {
                input,
                db,
                network_id,
                limit,
                job_id,
                session_id,
                device_id,
                event_kind,
            } => {
                let mut events = match input {
                    Some(input) => {
                        let payload: ItemList<EventHistoryItemSnapshot> = load_json(&input)?;
                        payload.into_items()
                    }
                    None => {
                        let db = db.ok_or_else(|| {
                            anyhow!(
                                "inspect events requires either <input> or --db with --network-id"
                            )
                        })?;
                        let network_id = network_id.ok_or_else(|| {
                            anyhow!("inspect events requires --network-id when using --db")
                        })?;
                        let control_plane = ControlPlane::open(db)?;
                        control_plane
                            .event_history(&network_id)?
                            .into_iter()
                            .map(event_history_snapshot_from_live)
                            .collect()
                    }
                };
                if let Some(job_id) = job_id.as_deref() {
                    events.retain(|event| event.job_id.as_deref() == Some(job_id));
                }
                if let Some(session_id) = session_id.as_deref() {
                    events.retain(|event| event.session_id.as_deref() == Some(session_id));
                }
                if let Some(device_id) = device_id.as_deref() {
                    events.retain(|event| event.device_id.as_deref() == Some(device_id));
                }
                if let Some(event_kind) = event_kind.as_deref() {
                    events.retain(|event| event.event_kind == event_kind);
                }
                if let Some(limit) = limit {
                    if events.len() > limit {
                        events = events[events.len() - limit..].to_vec();
                    }
                }
                render_event_history(&events, format)?
            }
            InspectSubcommand::Scheduler {
                input,
                db,
                network_id,
            } => {
                let payload = match input {
                    Some(input) => load_json(&input)?,
                    None => {
                        let db = db.ok_or_else(|| {
                            anyhow!("inspect scheduler requires either <input> or --db with --network-id")
                        })?;
                        let network_id = network_id.ok_or_else(|| {
                            anyhow!("inspect scheduler requires --network-id when using --db")
                        })?;
                        let control_plane = ControlPlane::open(db)?;
                        control_plane.scheduler_status(&network_id)?
                    }
                };
                render_scheduler_status(&payload, format)?
            }
            InspectSubcommand::Job { input, db, job_id } => {
                let payload: JobSchedulerStatusResponse = match input {
                    Some(input) => load_json(&input)?,
                    None => {
                        let db = db.ok_or_else(|| {
                            anyhow!("inspect job requires either <input> or --db with --job-id")
                        })?;
                        let job_id = job_id.ok_or_else(|| {
                            anyhow!("inspect job requires --job-id when using --db")
                        })?;
                        let control_plane = ControlPlane::open(db)?;
                        control_plane.job_scheduler_status(&job_id)?
                    }
                };
                render_job_scheduler_status(&payload, format)?
            }
            InspectSubcommand::WorkerLogs {
                input,
                home,
                node_id,
                network_id,
                worker_id,
                offset,
                max_bytes,
            } => {
                let payload: WorkerLogStatusResponse = match input {
                    Some(input) => load_json(&input)?,
                    None => {
                        let home = runtime_home_from_option(home)?;
                        let node_id = node_id.ok_or_else(|| {
                            anyhow!("inspect worker-logs requires --node-id when using --home")
                        })?;
                        let network_id = network_id.ok_or_else(|| {
                            anyhow!("inspect worker-logs requires --network-id when using --home")
                        })?;
                        let worker_id = worker_id.ok_or_else(|| {
                            anyhow!("inspect worker-logs requires --worker-id when using --home")
                        })?;
                        read_persisted_worker_logs(
                            &home,
                            &node_id,
                            &network_id,
                            &worker_id,
                            offset,
                            max_bytes,
                        )?
                    }
                };
                render_worker_log_status(&payload, format)?
            }
        },
        Command::Doctor(command) => {
            let payload: DoctorSnapshot = match command.input {
                Some(input) => load_json(&input)?,
                None => {
                    let db = command.db.ok_or_else(|| {
                        anyhow!("doctor requires either <input> or --db with --network-id")
                    })?;
                    let network_id = command
                        .network_id
                        .ok_or_else(|| anyhow!("doctor requires --network-id when using --db"))?;
                    build_live_doctor_snapshot(&db, &network_id)?
                }
            };
            let (rendered, ready) = render_doctor(&payload, format)?;
            if !ready {
                println!("{rendered}");
                std::process::exit(2);
            }
            rendered
        }
        Command::Mutate(command) => match command.command {
            MutateSubcommand::SubmitJob { input, confirm } => {
                let payload: SubmitWorkRequest = load_json(&input)?;
                build_submit_request(confirm, payload, format)?
            }
            MutateSubcommand::ReleaseLease { input, confirm } => {
                let payload: ReleaseLeaseMutation = load_json(&input)?;
                build_release_request(confirm, payload, format)?
            }
            MutateSubcommand::AckAssignment { input, confirm } => {
                let payload: AckAssignmentMutation = load_json(&input)?;
                build_ack_request(confirm, payload, format)?
            }
        },
        Command::Pytorch(command) => match command.command {
            PytorchSubcommand::Build {
                repo_root,
                provider,
                jobs,
            } => {
                let repo_root = match repo_root {
                    Some(repo_root) => repo_root,
                    None => std::env::current_dir()?,
                };
                let report = cli::build_pytorch_runtime(&repo_root, &provider, jobs)?;
                render_pytorch_build(&report, format)?
            }
            PytorchSubcommand::Runtime { repo_root } => {
                let repo_root = match repo_root {
                    Some(repo_root) => repo_root,
                    None => std::env::current_dir()?,
                };
                let report = cli::inspect_pytorch_runtime(&repo_root)?;
                render_pytorch_runtime(&report, format)?
            }
            PytorchSubcommand::TrainerDeps {
                repo_root,
                with_quantized,
            } => {
                let repo_root = match repo_root {
                    Some(repo_root) => repo_root,
                    None => std::env::current_dir()?,
                };
                let report = cli::install_pytorch_trainer_deps(&repo_root, with_quantized)?;
                render_pytorch_trainer_deps(&report, format)?
            }
        },
    };

    println!("{output}");
    Ok(())
}

fn build_live_doctor_snapshot(db: &PathBuf, network_id: &str) -> Result<DoctorSnapshot> {
    let control_plane = ControlPlane::open(db)?;
    let scheduler = control_plane.scheduler_status(network_id)?;
    let sessions = scheduler
        .jobs
        .iter()
        .map(|job| control_plane.job_status(&job.job_id))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .filter_map(|status| {
            status
                .session
                .clone()
                .map(|session| work_session_metadata_from_status(&scheduler, &status, session))
        })
        .collect();

    Ok(DoctorSnapshot {
        networks: Some(control_plane.list_networks()?),
        topology: None,
        scheduler: Some(scheduler.clone()),
        role_health: Some(RoleHealthSnapshot {
            role_groups: scheduler.role_groups.clone(),
            sessions,
        }),
        recovery: None,
    })
}

fn runtime_home_from_option(home: Option<PathBuf>) -> Result<RuntimeHome> {
    match home {
        Some(home) => Ok(RuntimeHome::new(home)),
        None => RuntimeHome::discover().map_err(|error| anyhow!(error.to_string())),
    }
}

fn work_session_metadata_from_status(
    scheduler: &NetworkSchedulerStatusResponse,
    status: &WorkJobStatusResponse,
    session: shared::WorkSessionStatus,
) -> WorkSessionMetadata {
    let role = scheduler
        .role_groups
        .iter()
        .find(|group| group.session_id == session.session_id)
        .map(|group| group.role)
        .or_else(|| {
            scheduler
                .role_groups
                .iter()
                .find(|group| group.job_id == status.job_id)
                .map(|group| group.role)
        })
        .unwrap_or(RoleKind::Learner);

    WorkSessionMetadata {
        session_id: session.session_id,
        status: session.status,
        active_segment_id: session.active_segment_id,
        workload_kind: status.workload_kind,
        role,
        state_owner_device_id: session.state_owner_device_id,
        state_transfer_policy: session.state_transfer_policy,
        state_sequence_position: session.state_sequence_position,
        latest_batch_size: session.latest_batch_size,
        latest_active_work_items: session.latest_active_work_items,
        latest_deferred_work_items: session.latest_deferred_work_items,
        lease_target_worker_count: session.lease_target_worker_count,
        lease_target_batch_size: session.lease_target_batch_size,
        cohort_key: session.cohort_key,
        cohort_total_items: session.cohort_total_items,
        cohort_ready_items: session.cohort_ready_items,
        cohort_blocked_items: session.cohort_blocked_items,
        cohort_leased_items: session.cohort_leased_items,
        cohort_active_items: session.cohort_active_items,
        queue_status: None,
        ready_at: None,
        updated_at: session.updated_at,
        last_error: session.last_error,
        checkpoint: session.checkpoint,
        local_replica: None,
        replicas: session.replicas,
        work_lease: None,
        transfers: Vec::new(),
        role_telemetry: session.role_telemetry,
        rollout_engine: session.rollout_engine,
        observability_events: session.observability_events,
    }
}

fn event_history_snapshot_from_live(
    value: control_plane::EventHistoryItem,
) -> EventHistoryItemSnapshot {
    EventHistoryItemSnapshot {
        event_id: value.event_id,
        network_id: value.network_id,
        job_id: value.job_id,
        session_id: value.session_id,
        device_id: value.device_id,
        role: value.role,
        event_kind: value.event_kind,
        detail: value.detail,
        created_at: value.created_at,
    }
}
