use zipml_preference::{demo_seed, PreferenceSession, PreferenceWindowResult};
use zipml_shared::WorkloadKind;

fn main() {
    let seed = demo_seed(WorkloadKind::OnlineDpo);
    let mut session = PreferenceSession::open(seed).expect("open preference session");
    let mut committed = 0_u64;

    while let Some(step) = session.prepare_next_step().expect("prepare step") {
        committed += 1;
        let outcome = session
            .commit_window(
                PreferenceWindowResult {
                    window_id: step.window.window_id,
                    pair_count: step.window.pair_count,
                    chosen_wins: u32::min(step.window.pair_count, 3),
                    loss_micros: 100 + committed * 10,
                    reward_margin_micros: 50 + committed as i64,
                },
                &format!("ckpt-{committed}"),
                "2026-07-01T02:00:00Z",
            )
            .expect("commit window");

        if outcome.session_complete {
            let evaluation = outcome.evaluation.expect("final evaluation");
            println!(
                "completed_windows={} optimizer_steps={} mean_loss_micros={} chosen_rate_micros={}",
                evaluation.windows_committed,
                outcome.optimizer_steps,
                evaluation.mean_loss_micros,
                evaluation.chosen_rate_micros
            );
        }
    }
}
