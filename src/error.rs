use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockHolder {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
}

impl LockHolder {
    fn is_empty(&self) -> bool {
        self.pid.is_none() && self.started_at.is_none() && self.command.is_none()
    }
}

fn lock_holder_suffix(holder: &Option<LockHolder>) -> String {
    let Some(holder) = holder.as_ref().filter(|holder| !holder.is_empty()) else {
        return String::new();
    };
    let mut parts = Vec::new();
    if let Some(pid) = holder.pid {
        parts.push(format!("pid {pid}"));
    }
    if let Some(started_at) = &holder.started_at {
        parts.push(format!("started {started_at}"));
    }
    if let Some(command) = &holder.command {
        parts.push(format!("`{command}`"));
    }
    format!(" ({})", parts.join(", "))
}

#[derive(Debug, Error)]
pub enum MinSyncError {
    #[error("not initialized — run `minsync init` first")]
    NotInitialized,

    #[error("already initialized — use --force to reinitialize")]
    AlreadyInitialized,

    #[error("another sync is in progress{}", lock_holder_suffix(.holder))]
    LockFailed { holder: Option<LockHolder> },

    #[error(
        "the embedder changed since this index was built ({why}) — run `minsync sync --reembed` \
         to rebuild every vector with the configured embedder (stored chunk text and sparse \
         vectors are reused, no file is re-read), or restore the previous [embedder] settings"
    )]
    EmbedderChanged { why: String },

    #[error("never synced — run `minsync sync --full` first")]
    NeverSynced,

    #[error("sparse index is not ready: {0} — run `minsync sync`")]
    SparseNotReady(String),

    #[error("query text is required")]
    EmptyQuery,

    #[error("vector store error: {0}")]
    VectorStore(String),

    #[error("embedding failed: {0}")]
    Embedding(String),

    #[error("config error: {0}")]
    Config(String),

    #[error("manifest error: {0}")]
    Manifest(String),

    #[error("embedder timeout: {0}")]
    Timeout(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("toml parse error: {0}")]
    TomlParse(#[from] toml::de::Error),

    #[error("toml serialize error: {0}")]
    TomlSerialize(#[from] toml::ser::Error),

    #[error("{0}")]
    Other(String),

    #[error("{message}")]
    Stage { code: &'static str, message: String },
}

impl MinSyncError {
    pub fn stage(code: &'static str, message: impl Into<String>) -> Self {
        Self::Stage {
            code,
            message: message.into(),
        }
    }

    pub fn exit_code(&self) -> i32 {
        match self {
            Self::LockFailed { .. } => 3,
            Self::VectorStore(_) => 4,
            Self::Embedding(_) => 5,
            Self::Timeout(_) => 7,
            Self::EmbedderChanged { .. } => 8,
            _ => 1,
        }
    }
}

pub type Result<T> = std::result::Result<T, MinSyncError>;

impl From<inl_core::InlError> for MinSyncError {
    fn from(error: inl_core::InlError) -> Self {
        use inl_core::InlError;
        match error {
            InlError::Config(message) => Self::Config(message),
            InlError::Timeout(message) => Self::Timeout(message),
            InlError::Inference(message) | InlError::InvalidInput(message) => {
                Self::Embedding(message)
            }
            InlError::Io(error) => Self::Io(error),
            InlError::Json(error) => Self::Json(error),
            InlError::Other(message) => Self::Other(message),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeout_has_distinct_exit_code() {
        let error = MinSyncError::Timeout("native batch stuck".to_string());
        assert_eq!(error.exit_code(), 7);
        assert!(error.to_string().contains("native batch stuck"));
        for other in [
            MinSyncError::LockFailed { holder: None }.exit_code(),
            MinSyncError::VectorStore(String::new()).exit_code(),
            MinSyncError::Embedding(String::new()).exit_code(),
        ] {
            assert_ne!(other, 7);
        }
    }

    #[test]
    fn inference_errors_keep_their_class_and_exit_code() {
        use inl_core::InlError;
        let timeout = MinSyncError::from(InlError::Timeout("pass stuck".into()));
        assert!(matches!(timeout, MinSyncError::Timeout(ref m) if m.contains("pass stuck")));
        assert_eq!(timeout.exit_code(), 7);

        let config = MinSyncError::from(InlError::Config("bad device".into()));
        assert!(matches!(config, MinSyncError::Config(ref m) if m == "bad device"));
        assert_eq!(config.exit_code(), 1);

        for inference in [
            InlError::Inference("load failed".into()),
            InlError::InvalidInput("too long".into()),
        ] {
            let mapped = MinSyncError::from(inference);
            assert!(matches!(mapped, MinSyncError::Embedding(_)), "{mapped:?}");
            assert_eq!(mapped.exit_code(), 5);
        }

        let io = MinSyncError::from(InlError::Io(std::io::Error::other("disk")));
        assert!(matches!(io, MinSyncError::Io(_)));
        let other = MinSyncError::from(InlError::Other("misc".into()));
        assert!(matches!(other, MinSyncError::Other(ref m) if m == "misc"));
    }
}
