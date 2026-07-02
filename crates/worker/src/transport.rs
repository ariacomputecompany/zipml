use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::WorkerRuntimeError;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SampleEnvelope {
    pub sample_id: String,
    pub session_id: String,
    pub payload_bytes: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct SampleTransportConfig {
    pub max_queue_items: usize,
    pub max_queue_bytes: u64,
    pub max_inflight_items: usize,
    pub max_payload_bytes: u64,
}

impl Default for SampleTransportConfig {
    fn default() -> Self {
        Self {
            max_queue_items: 512,
            max_queue_bytes: 128 * 1024 * 1024,
            max_inflight_items: 256,
            max_payload_bytes: 8 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SampleTransportStatus {
    pub queued_items: usize,
    pub queued_bytes: u64,
    pub inflight_items: usize,
    pub dropped_items: u64,
    pub backpressure_ratio: f64,
}

pub struct SampleTransport {
    config: SampleTransportConfig,
    queue: VecDeque<SampleEnvelope>,
    queued_bytes: u64,
    inflight_items: usize,
    dropped_items: u64,
}

impl SampleTransport {
    pub fn new(config: SampleTransportConfig) -> Result<Self, WorkerRuntimeError> {
        if config.max_queue_items == 0
            || config.max_queue_bytes == 0
            || config.max_inflight_items == 0
            || config.max_payload_bytes == 0
        {
            return Err(WorkerRuntimeError::InvalidSpec(
                "transport limits must be positive".to_string(),
            ));
        }
        Ok(Self {
            config,
            queue: VecDeque::new(),
            queued_bytes: 0,
            inflight_items: 0,
            dropped_items: 0,
        })
    }

    pub fn enqueue(&mut self, sample: SampleEnvelope) -> Result<(), WorkerRuntimeError> {
        if sample.payload_bytes > self.config.max_payload_bytes {
            self.dropped_items += 1;
            return Err(WorkerRuntimeError::PlacementBlocked(
                "sample exceeds transport payload budget".to_string(),
            ));
        }
        if self.queue.len() >= self.config.max_queue_items
            || self.queued_bytes.saturating_add(sample.payload_bytes) > self.config.max_queue_bytes
        {
            self.dropped_items += 1;
            return Err(WorkerRuntimeError::PlacementBlocked(
                "sample transport queue is backpressured".to_string(),
            ));
        }
        self.queued_bytes = self.queued_bytes.saturating_add(sample.payload_bytes);
        self.queue.push_back(sample);
        Ok(())
    }

    pub fn dequeue_batch(&mut self, max_items: usize) -> Vec<SampleEnvelope> {
        let budget = max_items.min(
            self.config
                .max_inflight_items
                .saturating_sub(self.inflight_items),
        );
        let mut batch = Vec::with_capacity(budget);
        for _ in 0..budget {
            let Some(sample) = self.queue.pop_front() else {
                break;
            };
            self.queued_bytes = self.queued_bytes.saturating_sub(sample.payload_bytes);
            self.inflight_items += 1;
            batch.push(sample);
        }
        batch
    }

    pub fn acknowledge(&mut self, count: usize) {
        self.inflight_items = self.inflight_items.saturating_sub(count);
    }

    pub fn status(&self) -> SampleTransportStatus {
        let item_ratio = self.queue.len() as f64 / self.config.max_queue_items as f64;
        let byte_ratio = self.queued_bytes as f64 / self.config.max_queue_bytes as f64;
        let inflight_ratio = self.inflight_items as f64 / self.config.max_inflight_items as f64;
        SampleTransportStatus {
            queued_items: self.queue.len(),
            queued_bytes: self.queued_bytes,
            inflight_items: self.inflight_items,
            dropped_items: self.dropped_items,
            backpressure_ratio: item_ratio.max(byte_ratio).max(inflight_ratio),
        }
    }
}
