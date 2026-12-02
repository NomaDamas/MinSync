//! Expected-doc-id sampling: recompute the doc IDs a file should produce and
//! compare them against the store.

use crate::chunker::Chunker;
use crate::config::Config;
use crate::error::{MinSyncError, Result};
use crate::file_size::{
    bytes_content_hash, image_mime_for_path, read_bytes_file, read_text_file, size_guard_message,
    ReadTextError,
};
use crate::id::{compute_doc_id, doc_ids_for_chunks};
use crate::manifest::Manifest;
use crate::normalize::normalize_text;
use std::io::ErrorKind;
use std::path::Path;

pub(super) fn sample_paths(manifest: &Manifest, sample: Option<usize>) -> Vec<String> {
    let mut paths: Vec<_> = manifest.files.keys().cloned().collect();
    paths.sort();
    if let Some(limit) = sample {
        paths.truncate(limit);
    }
    paths
}

pub(super) fn expected_doc_ids(
    root: &Path,
    path: &str,
    config: &Config,
    chunker: &dyn Chunker,
) -> Result<Vec<String>> {
    if config.embedder.id.starts_with("native-multimodal:") && image_mime_for_path(path).is_some() {
        let bytes = match read_bytes_file(&root.join(path), config.sync.max_file_bytes) {
            Ok(bytes) => bytes,
            Err(ReadTextError::TooLarge { size, limit }) => {
                return Err(MinSyncError::Manifest(size_guard_message(size, limit)))
            }
            Err(ReadTextError::Io(error)) => return Err(MinSyncError::Io(error)),
        };
        if bytes.is_empty() {
            return Ok(Vec::new());
        }
        let content_hash = bytes_content_hash(&bytes);
        return Ok(vec![compute_doc_id(
            &config.source_id,
            path,
            chunker.schema_id(),
            crate::sync::IMAGE_CHUNK_TYPE,
            &content_hash,
            0,
        )]);
    }
    if let Some(kind) = crate::media::media_kind_for_path(path) {
        if config.embedder.id.starts_with("native-multimodal:")
            && crate::embedder::multimodal::serves_media(&config.embedder, kind)
            && crate::media::tools_available()
        {
            return expected_media_doc_ids(root, path, kind, config, chunker);
        }
    }
    let raw_text = match read_text_file(&root.join(path), config.sync.max_file_bytes) {
        Ok(text) => text,
        Err(ReadTextError::TooLarge { size, limit }) => {
            return Err(MinSyncError::Manifest(size_guard_message(size, limit)))
        }
        Err(ReadTextError::Io(error)) if error.kind() == ErrorKind::InvalidData => String::new(),
        Err(ReadTextError::Io(error)) => return Err(MinSyncError::Io(error)),
    };
    let text = normalize_text(&raw_text, &config.normalize);
    let chunks = chunker.chunk(&text, path)?;

    Ok(
        doc_ids_for_chunks(&config.source_id, path, chunker.schema_id(), &chunks)
            .into_iter()
            .map(|(doc_id, _content_hash)| doc_id)
            .collect(),
    )
}

/// The doc ids of an audio or video file's windows, as `sync` would make them.
fn expected_media_doc_ids(
    root: &Path,
    path: &str,
    kind: crate::embedder::MediaKind,
    config: &Config,
    chunker: &dyn Chunker,
) -> Result<Vec<String>> {
    let file = root.join(path);
    let metadata = std::fs::metadata(&file)?;
    if let Some(message) =
        crate::file_size::size_guard_error(metadata.len(), config.sync.max_file_bytes)
    {
        return Err(MinSyncError::Manifest(message));
    }
    if metadata.len() == 0 {
        return Ok(Vec::new());
    }
    config.media.validate()?;
    let file_hash = crate::media::hash_file(&file)?;
    let duration_ms = crate::media::probe_duration_ms(&file)?;
    let (windows, _) = crate::media::plan_windows(duration_ms, &config.media);
    let chunk_type = crate::media::chunk_type_for(kind);
    Ok(windows
        .into_iter()
        .map(|window| {
            let content_hash =
                crate::media::window_content_hash(&file_hash, kind, &config.media, window);
            compute_doc_id(
                &config.source_id,
                path,
                chunker.schema_id(),
                chunk_type,
                &content_hash,
                0,
            )
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::Manifest;

    fn manifest_with_paths(paths: &[&str]) -> Manifest {
        let mut manifest = Manifest::new("source-1");
        for path in paths {
            manifest.files.insert(
                path.to_string(),
                crate::manifest::ManifestFileEntry {
                    size: 0,
                    mtime_ns: 0,
                    content_hash: "hash".to_string(),
                    fingerprint: None,
                },
            );
        }
        manifest
    }

    #[test]
    fn test_sample_paths_sorted_and_limited() {
        let manifest = manifest_with_paths(&["c.txt", "a.txt", "b.txt"]);

        assert_eq!(
            sample_paths(&manifest, None),
            vec!["a.txt", "b.txt", "c.txt"]
        );
        assert_eq!(sample_paths(&manifest, Some(2)), vec!["a.txt", "b.txt"]);
        assert!(sample_paths(&manifest, Some(0)).is_empty());
    }
}
