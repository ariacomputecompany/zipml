use zipml_shared::{ArtifactChunkRecord, ArtifactTransferSessionRecord, RestoreOperationRecord};

use crate::types::ArtifactRuntimeError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransferChunkResult {
    pub bytes_moved: u64,
    pub verified: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoreChunkResult {
    pub bytes_restored: u64,
    pub verified: bool,
}

pub trait ArtifactBackend {
    fn backend_name(&self) -> &'static str;

    fn transfer_chunk(
        &mut self,
        session: &ArtifactTransferSessionRecord,
        chunk: &ArtifactChunkRecord,
    ) -> Result<TransferChunkResult, ArtifactRuntimeError>;

    fn restore_chunk(
        &mut self,
        operation: &RestoreOperationRecord,
        chunk: &ArtifactChunkRecord,
    ) -> Result<RestoreChunkResult, ArtifactRuntimeError>;
}
