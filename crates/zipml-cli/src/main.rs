use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use zipml_cli::{
    build_ack_request, build_release_request, build_submit_request, load_json, render_checkpoints,
    render_doctor, render_evals, render_job_status, render_networks, render_planner_status,
    render_recovery, render_replays, render_role_assignment, render_role_health,
    render_scheduler_status, render_topology, render_training_job, AckAssignmentMutation,
    DoctorSnapshot, ItemList, OutputFormat, RecoverySnapshot, ReleaseLeaseMutation,
    RoleHealthSnapshot,
};
use zipml_shared::{
    CheckpointRecord, EvaluationResult, ListNetworksResponse, NetworkSchedulerStatusResponse,
    PlannerWorkloadResponse, ReplayTrace, RoleAssignment, SubmitWorkRequest, TopologyResponse,
    TrainingJob, WorkJobStatusResponse,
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
    Status(StatusCommand),
    Doctor(DoctorCommand),
    Mutate(MutateCommand),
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
