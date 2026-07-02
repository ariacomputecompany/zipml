use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use cli::{
    build_ack_request, build_release_request, build_submit_request, load_json, render_checkpoints,
    render_doctor, render_evals, render_event_history, render_job_scheduler_status,
    render_job_status, render_networks, render_observability_manifest, render_planner_status,
    render_recovery, render_release_readiness, render_replays, render_role_assignment,
    render_role_health, render_scheduler_status, render_topology, render_training_job,
    render_verification_runs, AckAssignmentMutation, DoctorSnapshot, EventHistoryItemSnapshot,
    ItemList, OutputFormat, RecoverySnapshot, ReleaseLeaseMutation, RoleHealthSnapshot,
};
use shared::{
    canonical_observability_manifest, canonical_release_readiness_policy,
    canonical_scenario_matrix, evaluate_release_readiness, CheckpointRecord, EvaluationResult,
    JobSchedulerStatusResponse, ListNetworksResponse, NetworkSchedulerStatusResponse,
    PlannerWorkloadResponse, ReplayTrace, RoleAssignment, SubmitWorkRequest, TopologyResponse,
    TrainingJob, VerificationRunRecord, WorkJobStatusResponse, WorkloadKind,
};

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
}

#[derive(Parser)]
struct StatusCommand {
    #[command(subcommand)]
    command: StatusSubcommand,
}

#[derive(Subcommand)]
enum StatusSubcommand {
    Planner { input: PathBuf },
    Scheduler { input: PathBuf },
    RoleHealth { input: PathBuf },
    Recovery { input: PathBuf },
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
        input: PathBuf,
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
    Job {
        input: PathBuf,
    },
}

#[derive(Parser)]
struct DoctorCommand {
    input: PathBuf,
}

#[derive(Parser)]
struct MutateCommand {
    #[command(subcommand)]
    command: MutateSubcommand,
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
        },
        Command::Inspect(command) => match command.command {
            InspectSubcommand::Manifest => {
                let payload = canonical_observability_manifest();
                render_observability_manifest(&payload, format)?
            }
            InspectSubcommand::Events {
                input,
                limit,
                job_id,
                session_id,
                device_id,
                event_kind,
            } => {
                let payload: ItemList<EventHistoryItemSnapshot> = load_json(&input)?;
                let mut events = payload.into_items();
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
            InspectSubcommand::Job { input } => {
                let payload: JobSchedulerStatusResponse = load_json(&input)?;
                render_job_scheduler_status(&payload, format)?
            }
        },
        Command::Doctor(command) => {
            let payload: DoctorSnapshot = load_json(&command.input)?;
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
    };

    println!("{output}");
    Ok(())
}
