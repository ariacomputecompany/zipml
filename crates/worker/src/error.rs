use std::fmt::{Display, Formatter};
use std::io;

#[derive(Debug)]
pub enum WorkerRuntimeError {
    Io(io::Error),
    Serde(serde_json::Error),
    InvalidSpec(String),
    InvalidState(String),
    UnknownWorker(String),
    PlacementBlocked(String),
}

impl Display for WorkerRuntimeError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "io error: {error}"),
            Self::Serde(error) => write!(f, "serialization error: {error}"),
            Self::InvalidSpec(message) => write!(f, "invalid worker spec: {message}"),
            Self::InvalidState(message) => write!(f, "invalid runtime state: {message}"),
            Self::UnknownWorker(worker_id) => write!(f, "unknown worker {worker_id}"),
            Self::PlacementBlocked(message) => write!(f, "placement blocked: {message}"),
        }
    }
}

impl std::error::Error for WorkerRuntimeError {}

impl From<io::Error> for WorkerRuntimeError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<serde_json::Error> for WorkerRuntimeError {
    fn from(value: serde_json::Error) -> Self {
        Self::Serde(value)
    }
}
