use preference::backend::select_trainer_backend;
use preference::demo_seed;
use preference::runtime::{demo_window_source, PreferenceLearnerRuntime};
use preference::types::PreferenceRuntimeConfig;
use shared::WorkloadKind;
use time::OffsetDateTime;

fn main() {
    let seed = demo_seed(WorkloadKind::OnlineDpo);
    let source = demo_window_source(WorkloadKind::OnlineDpo);
    let artifact_root = std::env::temp_dir().join(format!(
        "zipml-preference-e2e-{}",
        OffsetDateTime::now_utc().unix_timestamp_nanos()
    ));
    let backend =
        select_trainer_backend(&seed, artifact_root, None).expect("select preference backend");
    let mut runtime =
        PreferenceLearnerRuntime::new(seed, source, PreferenceRuntimeConfig::default(), backend)
            .expect("build preference runtime");
    let report = runtime.run_to_completion().expect("run preference runtime");
    let evaluation = report.evaluations.last().expect("final evaluation");

    println!(
        "completed_windows={} optimizer_steps={} mean_loss_micros={} chosen_rate_micros={}",
        evaluation.windows_committed,
        report.metrics.optimizer_steps_completed,
        evaluation.mean_loss_micros,
        evaluation.chosen_rate_micros
    );
}
