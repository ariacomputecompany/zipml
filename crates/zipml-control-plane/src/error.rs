use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCode {
    Conflict,
    InvalidArgument,
    NotFound,
    Rejected,
    Storage,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErrorDetail {
    pub code: ErrorCode,
    pub reason: String,
    pub message: String,
}

#[derive(Debug, Error)]
pub enum ControlPlaneError {
    #[error("{message}")]
    Detail {
        code: ErrorCode,
        reason: String,
        message: String,
    },
    #[error("storage error: {0}")]
    Storage(#[from] rusqlite::Error),
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("time formatting error: {0}")]
    Time(#[from] time::error::Format),
}

impl ControlPlaneError {
    pub fn detail(code: ErrorCode, reason: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Detail {
            code,
            reason: reason.into(),
            message: message.into(),
        }
    }

    pub fn conflict(reason: impl Into<String>, message: impl Into<String>) -> Self {
        Self::detail(ErrorCode::Conflict, reason, message)
    }

    pub fn invalid(reason: impl Into<String>, message: impl Into<String>) -> Self {
        Self::detail(ErrorCode::InvalidArgument, reason, message)
    }

    pub fn not_found(reason: impl Into<String>, message: impl Into<String>) -> Self {
        Self::detail(ErrorCode::NotFound, reason, message)
    }

    pub fn rejected(reason: impl Into<String>, message: impl Into<String>) -> Self {
        Self::detail(ErrorCode::Rejected, reason, message)
    }

    pub fn as_detail(&self) -> ErrorDetail {
        match self {
            Self::Detail {
                code,
                reason,
                message,
            } => ErrorDetail {
                code: *code,
                reason: reason.clone(),
                message: message.clone(),
            },
            Self::Storage(error) => ErrorDetail {
                code: ErrorCode::Storage,
                reason: "storage_error".to_string(),
                message: error.to_string(),
            },
            Self::Serde(error) => ErrorDetail {
                code: ErrorCode::Storage,
                reason: "serialization_error".to_string(),
                message: error.to_string(),
            },
            Self::Time(error) => ErrorDetail {
                code: ErrorCode::Storage,
                reason: "clock_error".to_string(),
                message: error.to_string(),
            },
        }
    }
}

pub type Result<T> = std::result::Result<T, ControlPlaneError>;
