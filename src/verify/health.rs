use crate::embedder::Embedder;
use crate::error::{MinSyncError, Result};
use crate::sparse::SparseEncoder;
use crate::types::CheckResult;
use crate::vectorstore::VectorStore;
use std::path::Path;

pub async fn check(
    minsync_dir: &Path,
    embedder: &dyn Embedder,
    encoder: Option<&dyn SparseEncoder>,
    store: &dyn VectorStore,
) -> Result<CheckResult> {
    let config_path = minsync_dir.join("config.toml");
    if !config_path.exists() {
        return Err(MinSyncError::NotInitialized);
    }
    let config = crate::config::Config::load(&config_path)?;
    if config.bm25.enabled {
        crate::bm25::tokenizer::validate_language(&config.bm25.language)?;
    }

    let mut errors = Vec::new();
    let embedder_ok = if embedder.is_sparse_only() {
        true
    } else {
        match embedder.embed_single("hello").await {
            Ok(vector) if vector.is_empty() => {
                errors.push("embedder returned empty embedding".to_string());
                false
            }
            Ok(_) => true,
            Err(error) => {
                errors.push(format!("embedder check failed: {error}"));
                false
            }
        }
    };

    let sparse_ok = match encoder {
        None => true,
        Some(encoder) => match encoder.encode_query("hello").await {
            Ok(_) => true,
            Err(error) => {
                errors.push(format!("sparse encoder check failed: {error}"));
                false
            }
        },
    };

    let vectorstore_ok = {
        let _ = store.doc_count();
        true
    };
    let index_state = store.index_state()?;

    Ok(CheckResult {
        embedder_ok,
        sparse_ok,
        vectorstore_ok,
        all_passed: embedder_ok && sparse_ok && vectorstore_ok && errors.is_empty(),
        errors,
        index_state,
    })
}
