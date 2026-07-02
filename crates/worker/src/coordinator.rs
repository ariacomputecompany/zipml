use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::transport::SampleTransportStatus;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct DrainCoordinatorConfig {
    pub pause_backpressure_ratio: f64,
    pub resume_backpressure_ratio: f64,
    pub max_inflight_items: usize,
}

impl Default for DrainCoordinatorConfig {
    fn default() -> Self {
        Self {
            pause_backpressure_ratio: 0.80,
            resume_backpressure_ratio: 0.35,
            max_inflight_items: 128,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum DrainDirectiveKind {
    Continue,
    PauseIngress,
    DrainLearner,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DrainDirective {
    pub kind: DrainDirectiveKind,
    #[serde(default)]
    pub paused_worker_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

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
