use std::collections::BTreeSet;

use shared::{DrainCoordinatorConfig, DrainDirective, DrainDirectiveKind, SampleTransportStatus};

pub struct LearnerDrainCoordinator {
    config: DrainCoordinatorConfig,
    paused_worker_ids: BTreeSet<String>,
}

impl LearnerDrainCoordinator {
    pub fn new(config: DrainCoordinatorConfig) -> Self {
        Self {
            config,
            paused_worker_ids: BTreeSet::new(),
        }
    }

    pub fn evaluate(
        &mut self,
        transport: &SampleTransportStatus,
        active_worker_ids: &[String],
    ) -> DrainDirective {
        let should_pause = transport.backpressure_ratio >= self.config.pause_backpressure_ratio
            || transport.inflight_items >= self.config.max_inflight_items;
        let should_resume = transport.backpressure_ratio <= self.config.resume_backpressure_ratio
            && transport.inflight_items < self.config.max_inflight_items;

        if should_pause {
            self.paused_worker_ids = active_worker_ids.iter().cloned().collect();
            return DrainDirective {
                kind: DrainDirectiveKind::PauseIngress,
                paused_worker_ids: self.paused_worker_ids.iter().cloned().collect(),
                reason: Some("transport_backpressure".to_string()),
            };
        }

        if !self.paused_worker_ids.is_empty() && !should_resume {
            return DrainDirective {
                kind: DrainDirectiveKind::DrainLearner,
                paused_worker_ids: self.paused_worker_ids.iter().cloned().collect(),
                reason: Some("learner_drain_in_progress".to_string()),
            };
        }

        self.paused_worker_ids.clear();
        DrainDirective {
            kind: DrainDirectiveKind::Continue,
            paused_worker_ids: Vec::new(),
            reason: None,
        }
    }
}
