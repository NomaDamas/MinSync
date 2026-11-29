//! Batch indexing: read, normalize, chunk and derive doc IDs for a group of
//! files, embed every missing chunk of the group in one call, and write the
//! whole group to the store with one commit per kind of write.
//!
//! Per batch of N files the store sees exactly: one `existing_ids`, one
//! `update` (reused chunks), one `insert_new` (new chunks), and one delete for
//! removed files. The cost of a LanceDB write is dominated by the commit, not
//! the rows, so N files cost about what one did.
//!
//! The stale-chunk sweep (an edited file's old rows) is NOT part of the batch:
//! [`sweep_stale_rows`] runs after the batch's new rows have their sparse
//! vectors. A file's old rows are the only ones a sparse query can still find
//! until then, so sweeping them with the batch would leave the file out of
//! every lexical search between the sweep and the encode.
//!
//! One bad file must not sink the run. With `[sync] on_file_error = "skip"`
//! (the default) a file whose read, chunk, token-count, embed or store step
//! fails is recorded in `SyncResult.files_failed` and the rest proceeds; a
//! batch commit that fails is retried file by file to find the culprit.
//! `"fail"` aborts on the first error instead.

use crate::chunker::Chunker;
use crate::config::{Config, OnFileError};
use crate::embedder::{Embedder, ImageInput, MediaInput, MediaKind};
use crate::error::{MinSyncError, Result};
use crate::file_size::{
    bytes_content_hash, image_mime_for_path, read_bytes_file, read_text_file, size_guard_error,
    size_guard_message, ReadTextError,
};
use crate::id::{compute_doc_id, doc_ids_for_chunks};
use crate::media::{self, MediaWindow};
use crate::normalize::normalize_text;
use crate::types::{Chunk, FileFailure, FileStage, SyncResult};
use crate::vectorstore::{Document, DocumentUpdate, Filter, VectorStore};
use std::collections::HashSet;
use std::path::Path;

/// Audio or video windows cut and embedded per call: a window is a megabyte or two once cut.
const MEDIA_WINDOWS_PER_CALL: usize = 4;

/// Chunk type stored for a standalone image file embedded directly via a
/// multimodal embedder (e.g. `native-multimodal:google/embeddinggemma-2`).
pub(crate) const IMAGE_CHUNK_TYPE: &str = "image";

pub(super) struct SyncFileContext<'a> {
    pub config: &'a Config,
    pub chunker: &'a dyn Chunker,
    pub embedder: &'a dyn Embedder,
    pub store: &'a mut dyn VectorStore,
    pub sync_token: &'a str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BatchKind {
    /// Added or modified file: (re)index its chunks.
    Index,
    /// File removed from the tree: drop all of its chunks.
    Delete,
}

pub(super) struct BatchItem {
    pub path: String,
    pub kind: BatchKind,
    /// A resumed run already committed this path with older content. Its
    /// rows carry the reused sync token, so the stale sweep cannot tell them
    /// from fresh ones: clear the path before indexing.
    pub purge_first: bool,
}

struct PreparedChunk {
    chunk: Chunk,
    doc_id: String,
    content_hash: String,
    image: Option<ImageInput>,
    /// An audio or video window: the file it is cut from, cut only when it is embedded so a long
    /// recording never sits in memory as all its windows at once.
    media: Option<(std::path::PathBuf, MediaWindow)>,
}

struct PreparedFile<'a> {
    item: &'a BatchItem,
    chunks: Vec<PreparedChunk>,
    truncated: usize,
}

enum Prepared<'a> {
    /// The file vanished since the scan; treat it like a deletion.
    Gone,
    File(PreparedFile<'a>),
}

/// Consecutive failures (across files and batches, reset by any success)
/// after which the per-file retry concludes the failure is systemic and
/// aborts the run. Already-committed batches stay in `progress.jsonl`.
///
/// An embed failure is narrowed down to chunks (see [`embed_isolating`]) and
/// each chunk that fails all of its attempts counts **once**; a store failure
/// counts once per file.
const SYSTEMIC_STREAK: usize = 3;

/// An error tagged with the pipeline stage that produced it.
struct StageError {
    stage: FileStage,
    error: MinSyncError,
    /// The embed step already updated the systemic streak chunk by chunk, so
    /// the caller must not count this failure again.
    counted: bool,
    /// The streak limit was reached inside the embed step: abort the run.
    abort: bool,
}

fn at(stage: FileStage) -> impl Fn(MinSyncError) -> StageError {
    move |error| StageError {
        stage,
        error,
        counted: false,
        abort: false,
    }
}

/// How a failing embed call is narrowed down to the chunks that cause it.
pub(super) struct Isolation<'a> {
    /// Failed chunks in a row over the whole run; owned by the caller.
    pub streak: &'a mut usize,
    /// Failed chunks in a row after which the run aborts.
    pub limit: usize,
    /// Error of an identical whole-call attempt that already failed, so the
    /// same request is not sent again.
    pub known_failure: Option<MinSyncError>,
}

enum IsolatedFailure {
    /// The streak limit (or a deadline) was hit: abort the run.
    Abort(MinSyncError),
    /// At least one chunk stayed bad: the file fails, the run goes on.
    Chunk(MinSyncError),
}

/// Prefix an embedding error with the position of the chunk it is about.
fn with_chunk(error: MinSyncError, chunk: usize) -> MinSyncError {
    match error {
        MinSyncError::Embedding(message) => {
            MinSyncError::Embedding(format!("chunk {chunk}: {message}"))
        }
        other => other,
    }
}

/// Embed `texts`, narrowing a failing call down to the chunks that cause it.
///
/// A failing call over several chunks is halved and each half retried, so a
/// request-level failure (an over-limit token total, one input the server
/// rejects) costs about `2 * log2(n)` extra calls instead of `n`. A single
/// chunk is attempted `attempt_limit` times in total. A chunk that fails all
/// its attempts counts **once** toward the systemic streak; any successful
/// call resets the streak. When the streak reaches `limit` the failure is
/// systemic (embedder down, bad key) and the run aborts. A deadline
/// ([`MinSyncError::Timeout`]) always aborts: the embedder is stuck.
///
/// Every chunk is tried, so one report names every bad chunk of the file.
async fn embed_isolating(
    embedder: &dyn Embedder,
    texts: &[String],
    attempt_limit: usize,
    isolation: &mut Isolation<'_>,
    located: &[(&Document, usize)],
) -> std::result::Result<Vec<Vec<f32>>, IsolatedFailure> {
    let mut vectors: Vec<Option<Vec<f32>>> = vec![None; texts.len()];
    let mut first_failure: Option<MinSyncError> = None;
    let mut known = isolation.known_failure.take();
    let mut stack = Vec::with_capacity(texts.len().max(1));
    stack.push(0..texts.len());
    while let Some(range) = stack.pop() {
        let whole = range.start == 0 && range.end == texts.len();
        let outcome = match (whole, known.take()) {
            (true, Some(error)) => Err(error),
            _ => embedder.embed(&texts[range.clone()]).await,
        };
        let error = match outcome {
            Ok(embedded) if embedded.len() == range.len() => {
                *isolation.streak = 0;
                for (slot, vector) in vectors[range.clone()].iter_mut().zip(embedded) {
                    *slot = Some(vector);
                }
                continue;
            }
            Ok(embedded) => {
                return Err(IsolatedFailure::Abort(MinSyncError::Embedding(format!(
                    "expected {} embeddings, got {}",
                    range.len(),
                    embedded.len()
                ))));
            }
            Err(error @ MinSyncError::Timeout(_)) => return Err(IsolatedFailure::Abort(error)),
            Err(error) => error,
        };
        if range.len() > 1 {
            let middle = range.start + range.len() / 2;
            stack.push(middle..range.end);
            stack.push(range.start..middle);
            continue;
        }
        // A single chunk: the call above was attempt 1.
        let index = range.start;
        let mut last = error;
        let mut recovered = false;
        for _ in 1..attempt_limit {
            match embedder.embed(&texts[range.clone()]).await {
                Ok(embedded) if embedded.len() == 1 => {
                    vectors[index] = embedded.into_iter().next();
                    recovered = true;
                    break;
                }
                Ok(_) => {
                    last =
                        MinSyncError::Embedding("expected 1 embedding, got another count".into());
                }
                Err(error @ MinSyncError::Timeout(_)) => {
                    return Err(IsolatedFailure::Abort(error));
                }
                Err(error) => last = error,
            }
        }
        if recovered {
            *isolation.streak = 0;
            continue;
        }
        *isolation.streak += 1;
        let failure = with_chunk(last, located[index].1);
        if *isolation.streak >= isolation.limit {
            return Err(IsolatedFailure::Abort(failure));
        }
        if first_failure.is_none() {
            first_failure = Some(failure);
        }
    }
    if let Some(failure) = first_failure {
        return Err(IsolatedFailure::Chunk(failure));
    }
    Ok(vectors.into_iter().flatten().collect())
}

fn path_filter(source_id: &str, paths: Vec<String>) -> Filter {
    Filter::And(vec![
        Filter::Eq("source_id".to_string(), source_id.to_string()),
        Filter::In("path".to_string(), paths),
    ])
}

/// Prefix `error` with `path` unless its text already names it, keeping the
/// variant so exit codes are unchanged.
fn with_path(error: MinSyncError, path: &str) -> MinSyncError {
    if error.to_string().contains(path) {
        return error;
    }
    match error {
        MinSyncError::Io(error) => MinSyncError::Io(std::io::Error::new(
            error.kind(),
            format!("{path}: {error}"),
        )),
        MinSyncError::Embedding(message) => MinSyncError::Embedding(format!("{path}: {message}")),
        MinSyncError::VectorStore(message) => {
            MinSyncError::VectorStore(format!("{path}: {message}"))
        }
        MinSyncError::Manifest(message) => MinSyncError::Manifest(format!("{path}: {message}")),
        MinSyncError::Config(message) => MinSyncError::Config(format!("{path}: {message}")),
        MinSyncError::Timeout(message) => MinSyncError::Timeout(format!("{path}: {message}")),
        other => MinSyncError::Other(format!("{path}: {other}")),
    }
}

/// Record `failure` in `result` (skip mode) or abort with the path attached
/// (fail mode). A timeout always aborts: it means the embedder is stuck, not
/// that this file is bad, and it has its own exit code.
fn record_failure(
    skip: bool,
    path: &str,
    failure: StageError,
    result: &mut SyncResult,
) -> Result<()> {
    // An embedder deadline means the native runtime is wedged for the rest of
    // the process: skipping files would only time out again. Abort (exit 7);
    // `progress.jsonl` keeps what was already committed.
    if !skip || matches!(failure.error, MinSyncError::Timeout(_)) {
        return Err(with_path(failure.error, path));
    }
    tracing::warn!(
        path,
        stage = %failure.stage,
        error = %failure.error,
        "skipping file that failed to sync"
    );
    result.files_failed.push(FileFailure {
        path: path.to_string(),
        stage: failure.stage,
        error: failure.error.to_string(),
    });
    Ok(())
}

/// Embed raw `images`, narrowing a failing call down to the offending image
/// (same halving / systemic-streak contract as [`embed_isolating`]).
async fn embed_images_isolating(
    embedder: &dyn Embedder,
    images: &[ImageInput],
    attempt_limit: usize,
    isolation: &mut Isolation<'_>,
    located: &[(&Document, usize)],
) -> std::result::Result<Vec<Vec<f32>>, IsolatedFailure> {
    embed_inputs_isolating(
        |range| Box::pin(embedder.embed_images(&images[range])),
        images.len(),
        "image",
        attempt_limit,
        isolation,
        located,
    )
    .await
}

/// Embed already-cut audio or video `media`, narrowing a failing call down to the offending
/// window (the same contract as [`embed_images_isolating`]).
async fn embed_media_isolating(
    embedder: &dyn Embedder,
    media: &[MediaInput],
    attempt_limit: usize,
    isolation: &mut Isolation<'_>,
    located: &[(&Document, usize)],
) -> std::result::Result<Vec<Vec<f32>>, IsolatedFailure> {
    embed_inputs_isolating(
        |range| Box::pin(embedder.embed_media(&media[range])),
        media.len(),
        "media window",
        attempt_limit,
        isolation,
        located,
    )
    .await
}

type EmbedFuture<'a> =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<Vec<Vec<f32>>>> + Send + 'a>>;

/// The halving search both of the above run: `call(range)` embeds that range of the `count`
/// inputs; a failing range is split until the failing input is alone.
async fn embed_inputs_isolating<'a, F>(
    call: F,
    count: usize,
    noun: &str,
    attempt_limit: usize,
    isolation: &mut Isolation<'_>,
    located: &[(&Document, usize)],
) -> std::result::Result<Vec<Vec<f32>>, IsolatedFailure>
where
    F: Fn(std::ops::Range<usize>) -> EmbedFuture<'a>,
{
    let mut vectors: Vec<Option<Vec<f32>>> = vec![None; count];
    let mut first_failure: Option<MinSyncError> = None;
    let mut known = isolation.known_failure.take();
    let mut stack = Vec::with_capacity(count.max(1));
    stack.push(0..count);
    while let Some(range) = stack.pop() {
        let whole = range.start == 0 && range.end == count;
        let outcome = match (whole, known.take()) {
            (true, Some(error)) => Err(error),
            _ => call(range.clone()).await,
        };
        let error = match outcome {
            Ok(embedded) if embedded.len() == range.len() => {
                *isolation.streak = 0;
                for (slot, vector) in vectors[range.clone()].iter_mut().zip(embedded) {
                    *slot = Some(vector);
                }
                continue;
            }
            Ok(embedded) => {
                return Err(IsolatedFailure::Abort(MinSyncError::Embedding(format!(
                    "expected {} {noun} embeddings, got {}",
                    range.len(),
                    embedded.len()
                ))));
            }
            Err(error @ MinSyncError::Timeout(_)) => return Err(IsolatedFailure::Abort(error)),
            Err(error) => error,
        };
        if range.len() > 1 {
            let middle = range.start + range.len() / 2;
            stack.push(middle..range.end);
            stack.push(range.start..middle);
            continue;
        }
        let index = range.start;
        let mut last = error;
        let mut recovered = false;
        for _ in 1..attempt_limit {
            match call(range.clone()).await {
                Ok(embedded) if embedded.len() == 1 => {
                    vectors[index] = embedded.into_iter().next();
                    recovered = true;
                    break;
                }
                Ok(_) => {
                    last = MinSyncError::Embedding(format!(
                        "expected 1 {noun} embedding, got another count"
                    ));
                }
                Err(error @ MinSyncError::Timeout(_)) => {
                    return Err(IsolatedFailure::Abort(error));
                }
                Err(error) => last = error,
            }
        }
        if recovered {
            *isolation.streak = 0;
            continue;
        }
        *isolation.streak += 1;
        let failure = with_chunk(last, located[index].1);
        if *isolation.streak >= isolation.limit {
            return Err(IsolatedFailure::Abort(failure));
        }
        if first_failure.is_none() {
            first_failure = Some(failure);
        }
    }
    if let Some(failure) = first_failure {
        return Err(IsolatedFailure::Chunk(failure));
    }
    Ok(vectors.into_iter().flatten().collect())
}

/// An audio or video file as its windows: one chunk each, with the cut left for when it is
/// embedded. Rows carry no text (so file names never skew the lexical side), and their
/// `heading_path` is `path#t=START,END`.
async fn prepare_media_file<'a>(
    file_path: &Path,
    item: &'a BatchItem,
    context: &SyncFileContext<'_>,
    kind: MediaKind,
) -> std::result::Result<Prepared<'a>, StageError> {
    context
        .config
        .media
        .validate()
        .map_err(at(FileStage::Read))?;
    let metadata = match std::fs::metadata(file_path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Prepared::Gone),
        Err(error) => return Err(at(FileStage::Read)(MinSyncError::Io(error))),
    };
    let limit = context.config.sync.max_file_bytes;
    if let Some(message) = size_guard_error(metadata.len(), limit) {
        return Err(at(FileStage::SizeGuard)(MinSyncError::Manifest(message)));
    }
    if metadata.len() == 0 {
        return Ok(Prepared::File(PreparedFile {
            item,
            chunks: Vec::new(),
            truncated: 0,
        }));
    }
    let media_config = context.config.media;
    let path = file_path.to_path_buf();
    let (file_hash, windows, dropped) = tokio::task::spawn_blocking(move || {
        let file_hash = media::hash_file(&path)?;
        let duration_ms = media::probe_duration_ms(&path)?;
        let (windows, dropped) = media::plan_windows(duration_ms, &media_config);
        Ok::<_, MinSyncError>((file_hash, windows, dropped))
    })
    .await
    .map_err(|error| {
        at(FileStage::Read)(MinSyncError::Embedding(format!(
            "media probe task failed: {error}"
        )))
    })?
    .map_err(at(FileStage::Read))?;
    if dropped > 0 {
        tracing::warn!(
            path = %item.path,
            indexed = windows.len(),
            dropped,
            "audio/video file is longer than [media] max_windows allows; the end is not indexed"
        );
    }
    let chunk_type = media::chunk_type_for(kind);
    let chunks = windows
        .into_iter()
        .map(|window| {
            let content_hash = media::window_content_hash(&file_hash, kind, &media_config, window);
            let doc_id = compute_doc_id(
                context.config.source_id.as_str(),
                &item.path,
                context.chunker.schema_id(),
                chunk_type,
                &content_hash,
                0,
            );
            PreparedChunk {
                chunk: Chunk {
                    text: String::new(),
                    chunk_type: chunk_type.to_string(),
                    heading_path: media::window_heading(&item.path, window),
                },
                doc_id,
                content_hash,
                image: None,
                media: Some((file_path.to_path_buf(), MediaWindow { kind, window })),
            }
        })
        .collect();
    Ok(Prepared::File(PreparedFile {
        item,
        chunks,
        truncated: 0,
    }))
}

/// Read, normalize, chunk, count truncation and derive ids for one file.
///
/// When the configured embedder supports direct image embeddings (e.g.
/// `native-multimodal:google/embeddinggemma-2`), supported image files
/// (`.png`, `.jpg`, `.jpeg`, `.webp`) produce one `"image"` chunk backed by
/// raw encoded bytes instead of failing the UTF-8 text read.
async fn prepare_file<'a>(
    root: &Path,
    item: &'a BatchItem,
    context: &SyncFileContext<'_>,
) -> std::result::Result<Prepared<'a>, StageError> {
    let file_path = root.join(&item.path);
    if let Some(kind) = media::media_kind_for_path(&item.path) {
        if context.embedder.supports_media(kind) && media::tools_available() {
            return prepare_media_file(&file_path, item, context, kind).await;
        }
    }
    if context.embedder.supports_images() {
        if let Some(mime) = image_mime_for_path(&item.path) {
            let bytes = match read_bytes_file(&file_path, context.config.sync.max_file_bytes) {
                Ok(bytes) => bytes,
                Err(ReadTextError::TooLarge { size, limit }) => {
                    return Err(at(FileStage::SizeGuard)(MinSyncError::Manifest(
                        size_guard_message(size, limit),
                    )))
                }
                Err(ReadTextError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
                    return Ok(Prepared::Gone)
                }
                Err(ReadTextError::Io(error)) => {
                    return Err(at(FileStage::Read)(MinSyncError::Io(error)))
                }
            };
            if bytes.is_empty() {
                return Ok(Prepared::File(PreparedFile {
                    item,
                    chunks: Vec::new(),
                    truncated: 0,
                }));
            }
            let content_hash = bytes_content_hash(&bytes);
            let doc_id = compute_doc_id(
                context.config.source_id.as_str(),
                &item.path,
                context.chunker.schema_id(),
                IMAGE_CHUNK_TYPE,
                &content_hash,
                0,
            );
            let chunk = Chunk {
                // Image rows carry visual vectors only; leave `text` empty so
                // SPLADE stores an empty sparse vector and filename/folder
                // tokens never distort hybrid RRF rankings against real visual
                // similarity or OCR/VLM text mirrors.
                text: String::new(),
                chunk_type: IMAGE_CHUNK_TYPE.to_string(),
                heading_path: item.path.clone(),
            };
            return Ok(Prepared::File(PreparedFile {
                item,
                chunks: vec![PreparedChunk {
                    chunk,
                    doc_id,
                    content_hash,
                    image: Some(ImageInput {
                        bytes,
                        mime: Some(mime.to_string()),
                    }),
                    media: None,
                }],
                truncated: 0,
            }));
        }
    }

    let raw_text = match read_text_file(&file_path, context.config.sync.max_file_bytes) {
        Ok(text) => text,
        Err(ReadTextError::TooLarge { size, limit }) => {
            return Err(at(FileStage::SizeGuard)(MinSyncError::Manifest(
                size_guard_message(size, limit),
            )))
        }
        Err(ReadTextError::Io(error)) if error.kind() == std::io::ErrorKind::InvalidData => {
            String::new()
        }
        Err(ReadTextError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(Prepared::Gone)
        }
        Err(ReadTextError::Io(error)) => return Err(at(FileStage::Read)(MinSyncError::Io(error))),
    };
    let text = normalize_text(&raw_text, &context.config.normalize);
    let chunks = context
        .chunker
        .chunk(&text, &item.path)
        .map_err(at(FileStage::Chunk))?;
    let chunk_texts: Vec<String> = chunks.iter().map(|chunk| chunk.text.clone()).collect();
    let truncated = context
        .embedder
        .count_truncated(&chunk_texts)
        .await
        .map_err(at(FileStage::Truncate))?;
    if truncated > 0 {
        if let Some(max_length) = context.embedder.max_length() {
            tracing::warn!(
                "{truncated} chunks in {} hit the {max_length}-token limit and were truncated",
                item.path
            );
        } else {
            tracing::warn!(
                "{truncated} chunks in {} hit the embedder token limit and were truncated",
                item.path
            );
        }
    }
    let ids = doc_ids_for_chunks(
        context.config.source_id.as_str(),
        &item.path,
        context.chunker.schema_id(),
        &chunks,
    );
    Ok(Prepared::File(PreparedFile {
        item,
        chunks: chunks
            .into_iter()
            .zip(ids)
            .map(|(chunk, (doc_id, content_hash))| PreparedChunk {
                chunk,
                doc_id,
                content_hash,
                image: None,
                media: None,
            })
            .collect(),
        truncated,
    }))
}

/// Index/delete `items` as one unit. Every item either lands in the store
/// and in `result.files_processed*`, or (skip mode) in `result.files_failed`;
/// in fail mode the first error aborts with nothing recorded for the batch.
///
/// `systemic_streak` counts consecutive embed/store failures over the whole
/// run; the caller owns it so it survives from one batch to the next.
pub(super) async fn index_batch(
    root: &Path,
    items: &[BatchItem],
    mut context: SyncFileContext<'_>,
    result: &mut SyncResult,
    systemic_streak: &mut usize,
) -> Result<()> {
    let skip = context.config.sync.on_file_error == OnFileError::Skip;
    let failed_before = result.files_failed.len();

    // Read + chunk + id every file; files that vanished since the scan are
    // handled like deletions.
    let mut delete_paths: Vec<String> = Vec::new();
    let mut prepared: Vec<PreparedFile<'_>> = Vec::new();
    for item in items {
        if item.kind == BatchKind::Delete {
            delete_paths.push(item.path.clone());
            continue;
        }
        match prepare_file(root, item, &context).await {
            Ok(Prepared::Gone) => delete_paths.push(item.path.clone()),
            Ok(Prepared::File(file)) => prepared.push(file),
            Err(failure) => record_failure(skip, &item.path, failure, result)?,
        }
    }

    let prepared_items: Vec<&BatchItem> = prepared.iter().map(|file| file.item).collect();
    let batch_chunks: usize = prepared.iter().map(|file| file.chunks.len()).sum();
    match commit(prepared, &delete_paths, &mut context, result, None).await {
        Ok(()) => {
            if !prepared_items.is_empty() {
                *systemic_streak = 0;
            }
        }
        Err(failure) if !skip || matches!(failure.error, MinSyncError::Timeout(_)) => {
            return Err(failure.error)
        }
        Err(failure) => {
            tracing::warn!(
                stage = %failure.stage,
                error = %failure.error,
                "batch commit failed; retrying file by file"
            );
            // Embed/store failures that hit file after file are an outage or
            // a misconfiguration (embedder down, bad key, disk full), not bad
            // files. Give up after a few in a row, whether or not earlier
            // batches of this run succeeded, with the original error so the
            // hard failure (and its exit code) is preserved. While nothing
            // has succeeded yet, a batch whose every file failed is enough.
            let nothing_succeeded = result.files_processed == 0;
            let streak_limit = if nothing_succeeded {
                prepared_items.len().min(SYSTEMIC_STREAK)
            } else {
                SYSTEMIC_STREAK
            };
            // The same rule counted in chunks: with nothing committed yet,
            // failing every chunk of the batch is enough, so a lone failing
            // chunk still aborts, but one bad chunk among good ones does not.
            let chunk_limit = if nothing_succeeded {
                batch_chunks.clamp(1, SYSTEMIC_STREAK)
            } else {
                SYSTEMIC_STREAK
            };
            // With one file and nothing else to write, the batch commit was
            // already this file's whole embed call: do not send it again.
            let mut first_failure =
                (prepared_items.len() == 1 && delete_paths.is_empty()).then_some(failure);
            for item in prepared_items {
                let outcome = match first_failure.take() {
                    // Not an embed failure: a retry would repeat it as is.
                    Some(failure) if failure.stage != FileStage::Embed => Err(failure),
                    known => {
                        let mut isolation = Isolation {
                            streak: &mut *systemic_streak,
                            limit: chunk_limit,
                            known_failure: known.map(|failure| failure.error),
                        };
                        match prepare_file(root, item, &context).await {
                            Ok(Prepared::File(file)) => {
                                commit(vec![file], &[], &mut context, result, Some(&mut isolation))
                                    .await
                            }
                            Ok(Prepared::Gone) => {
                                commit(
                                    Vec::new(),
                                    std::slice::from_ref(&item.path),
                                    &mut context,
                                    result,
                                    None,
                                )
                                .await
                            }
                            Err(failure) => Err(failure),
                        }
                    }
                };
                match outcome {
                    Ok(()) => *systemic_streak = 0,
                    Err(failure) => {
                        if failure.abort {
                            result.files_failed.truncate(failed_before);
                            return Err(with_path(failure.error, &item.path));
                        }
                        // A chunk-level embed failure already moved the streak.
                        if !failure.counted {
                            let systemic =
                                matches!(failure.stage, FileStage::Embed | FileStage::Store);
                            *systemic_streak = if systemic { *systemic_streak + 1 } else { 0 };
                            if *systemic_streak >= streak_limit {
                                result.files_failed.truncate(failed_before);
                                return Err(with_path(failure.error, &item.path));
                            }
                        }
                        record_failure(skip, &item.path, failure, result)?;
                    }
                }
            }
            for path in &delete_paths {
                if let Err(failure) = commit(
                    Vec::new(),
                    std::slice::from_ref(path),
                    &mut context,
                    result,
                    None,
                )
                .await
                {
                    record_failure(skip, path, failure, result)?;
                }
            }
        }
    }

    let failed: HashSet<&str> = result.files_failed[failed_before..]
        .iter()
        .map(|failure| failure.path.as_str())
        .collect();
    let done: Vec<String> = items
        .iter()
        .filter(|item| !failed.contains(item.path.as_str()))
        .map(|item| item.path.clone())
        .collect();
    result.files_processed += done.len();
    result.files_processed_paths.extend(done);
    Ok(())
}

/// Write `files` and delete `delete_paths` in one pass: existence check,
/// embed, update, insert, stale sweep, delete. Counters in `result` move
/// only when every write succeeded.
async fn commit(
    files: Vec<PreparedFile<'_>>,
    delete_paths: &[String],
    context: &mut SyncFileContext<'_>,
    result: &mut SyncResult,
    isolation: Option<&mut Isolation<'_>>,
) -> std::result::Result<(), StageError> {
    let source_id = context.config.source_id.as_str();
    let schema_id = context.chunker.schema_id();
    let store_stage = at(FileStage::Store);
    let embed_stage = at(FileStage::Embed);

    // Files being re-indexed after a resume have old rows that carry this
    // run's token, so the stale sweep cannot tell them from fresh ones.
    // Their rows are cleared after embedding succeeded (see below) and their
    // chunks are all treated as new, so an embed failure leaves them intact.
    let purge: Vec<String> = files
        .iter()
        .filter(|file| file.item.purge_first)
        .map(|file| file.item.path.clone())
        .collect();
    let mut chunks_deleted = 0;
    let truncated_total: usize = files.iter().map(|file| file.truncated).sum();

    // One id-only existence check for the whole batch. Purged files skip it:
    // their rows are cleared before the insert, so every chunk is written new.
    let all_ids: Vec<String> = files
        .iter()
        .filter(|file| !file.item.purge_first)
        .flat_map(|file| file.chunks.iter().map(|prepared| prepared.doc_id.clone()))
        .collect();
    let existing: HashSet<String> = context.store.existing_ids(&all_ids).map_err(&store_stage)?;

    let mut reused: Vec<DocumentUpdate> = Vec::new();
    let mut docs_to_embed: Vec<Document> = Vec::new();
    let mut images_to_embed: Vec<Option<ImageInput>> = Vec::new();
    let mut media_to_embed: Vec<Option<(std::path::PathBuf, MediaWindow)>> = Vec::new();
    // Position of each new chunk within its own file, for error messages.
    let mut chunk_in_file: Vec<usize> = Vec::new();
    for file in files {
        let path = file.item.path.as_str();
        let mut new_in_file = 0;
        for prepared_chunk in file.chunks {
            let PreparedChunk {
                chunk,
                doc_id,
                content_hash,
                image,
                media,
            } = prepared_chunk;
            if existing.contains(&doc_id) {
                reused.push(DocumentUpdate {
                    id: doc_id,
                    seen_token: context.sync_token.to_string(),
                    path: path.to_string(),
                    heading_path: chunk.heading_path,
                });
            } else {
                docs_to_embed.push(Document {
                    id: doc_id,
                    embedding: Vec::new(),
                    text: chunk.text,
                    source_id: source_id.to_string(),
                    path: path.to_string(),
                    chunk_schema_id: schema_id.to_string(),
                    chunk_type: chunk.chunk_type,
                    heading_path: chunk.heading_path,
                    content_hash,
                    seen_token: context.sync_token.to_string(),
                });
                images_to_embed.push(image);
                media_to_embed.push(media);
                chunk_in_file.push(new_in_file);
                new_in_file += 1;
            }
        }
    }

    // Embed first: the slow, fallible step runs before any write, so a
    // failure leaves the store untouched by this batch.
    //
    // Identical chunk text or image bytes (same content hash) embeds once, and
    // vectors the store already holds for that hash are reused. Text chunks go
    // to the embedder longest first so consecutive batches pad far less; raw
    // image chunks go through `embed_images` into the same vector space.
    if context.embedder.is_sparse_only() {
        // Sparse-only workspace: the vector column is a required placeholder.
        for doc in &mut docs_to_embed {
            doc.embedding = vec![0.0; crate::config::SPARSE_ONLY_DIMENSION];
        }
    } else if !docs_to_embed.is_empty() {
        let mut seen_hashes: HashSet<&str> = HashSet::new();
        let mut unique: Vec<usize> = Vec::new();
        for (index, doc) in docs_to_embed.iter().enumerate() {
            if seen_hashes.insert(doc.content_hash.as_str()) {
                unique.push(index);
            }
        }
        let hashes: Vec<String> = unique
            .iter()
            .map(|&index| docs_to_embed[index].content_hash.clone())
            .collect();
        let mut vectors = context
            .store
            .fetch_embeddings_by_content_hash(&hashes)
            .map_err(&store_stage)?;

        let mut text_to_embed: Vec<usize> = Vec::new();
        let mut image_to_embed: Vec<usize> = Vec::new();
        let mut window_to_embed: Vec<usize> = Vec::new();
        for index in unique {
            if vectors.contains_key(&docs_to_embed[index].content_hash) {
                continue;
            }
            if images_to_embed[index].is_some() {
                image_to_embed.push(index);
            } else if media_to_embed[index].is_some() {
                window_to_embed.push(index);
            } else {
                text_to_embed.push(index);
            }
        }
        // Windows go in file order (and, within a file, in time order), the way they were made.
        window_to_embed.sort_unstable();
        text_to_embed.sort_by_key(|&index| std::cmp::Reverse(docs_to_embed[index].text.len()));
        let total_newly_embedded =
            text_to_embed.len() + image_to_embed.len() + window_to_embed.len();

        let mut isolation = isolation;
        if !text_to_embed.is_empty() {
            let texts: Vec<String> = text_to_embed
                .iter()
                .map(|&index| docs_to_embed[index].text.clone())
                .collect();
            let located: Vec<(&Document, usize)> = text_to_embed
                .iter()
                .map(|&index| (&docs_to_embed[index], chunk_in_file[index]))
                .collect();
            let mut embeddings = match isolation.as_deref_mut() {
                Some(isolation) => {
                    let attempts = if context.embedder.is_deterministic() {
                        1
                    } else {
                        context.config.embedder.max_retries.max(1)
                    };
                    embed_isolating(context.embedder, &texts, attempts, isolation, &located)
                        .await
                        .map_err(|failure| match failure {
                            IsolatedFailure::Abort(error) => StageError {
                                stage: FileStage::Embed,
                                error,
                                counted: true,
                                abort: true,
                            },
                            IsolatedFailure::Chunk(error) => StageError {
                                stage: FileStage::Embed,
                                error,
                                counted: true,
                                abort: false,
                            },
                        })?
                }
                None => context.embedder.embed(&texts).await.map_err(&embed_stage)?,
            };
            if embeddings.len() != texts.len() {
                return Err(embed_stage(MinSyncError::Embedding(format!(
                    "expected {} embeddings, got {}",
                    texts.len(),
                    embeddings.len()
                ))));
            }
            repair_non_finite_embeddings(
                context.embedder,
                &texts,
                &mut embeddings,
                context.config.embedder.max_retries,
                &located,
            )
            .await
            .map_err(&embed_stage)?;

            result.embedding_api_calls += 1;
            result.embedded_texts += texts.len();
            result.estimated_tokens += texts
                .iter()
                .map(|text| estimate_tokens(text))
                .sum::<usize>();
            for (&index, embedding) in text_to_embed.iter().zip(embeddings) {
                vectors.insert(docs_to_embed[index].content_hash.clone(), embedding);
            }
        }

        if !image_to_embed.is_empty() {
            let images: Vec<ImageInput> = image_to_embed
                .iter()
                .map(|&index| {
                    images_to_embed[index]
                        .clone()
                        .expect("image_to_embed only holds image chunks")
                })
                .collect();
            let located: Vec<(&Document, usize)> = image_to_embed
                .iter()
                .map(|&index| (&docs_to_embed[index], chunk_in_file[index]))
                .collect();
            let mut embeddings = match isolation.as_deref_mut() {
                Some(isolation) => {
                    let attempts = if context.embedder.is_deterministic() {
                        1
                    } else {
                        context.config.embedder.max_retries.max(1)
                    };
                    embed_images_isolating(context.embedder, &images, attempts, isolation, &located)
                        .await
                        .map_err(|failure| match failure {
                            IsolatedFailure::Abort(error) => StageError {
                                stage: FileStage::Embed,
                                error,
                                counted: true,
                                abort: true,
                            },
                            IsolatedFailure::Chunk(error) => StageError {
                                stage: FileStage::Embed,
                                error,
                                counted: true,
                                abort: false,
                            },
                        })?
                }
                None => context
                    .embedder
                    .embed_images(&images)
                    .await
                    .map_err(&embed_stage)?,
            };
            if embeddings.len() != images.len() {
                return Err(embed_stage(MinSyncError::Embedding(format!(
                    "expected {} image embeddings, got {}",
                    images.len(),
                    embeddings.len()
                ))));
            }
            for (slot, embedding) in embeddings.iter_mut().enumerate() {
                if !is_finite_embedding(embedding) {
                    let (doc, chunk) = located[slot];
                    return Err(embed_stage(MinSyncError::Embedding(format!(
                        "image embedding for {} (chunk {}, document {}) contains non-finite values",
                        doc.path, chunk, doc.id
                    ))));
                }
            }
            result.embedding_api_calls += 1;
            result.embedded_texts += images.len();
            for (&index, embedding) in image_to_embed.iter().zip(embeddings) {
                vectors.insert(docs_to_embed[index].content_hash.clone(), embedding);
            }
        }

        // Audio and video windows: cut just before they are embedded, a few at a time, so a long
        // recording is never all in memory. A window that fails is isolated like an image.
        for group in window_to_embed.chunks(MEDIA_WINDOWS_PER_CALL) {
            let mut inputs: Vec<MediaInput> = Vec::with_capacity(group.len());
            for &index in group {
                let (path, window) = media_to_embed[index]
                    .clone()
                    .expect("window_to_embed only holds media windows");
                let cut = tokio::task::spawn_blocking(move || media::cut_window(&path, &window))
                    .await
                    .map_err(|error| {
                        embed_stage(MinSyncError::Embedding(format!(
                            "media cut task failed: {error}"
                        )))
                    })?
                    .map_err(|error| with_chunk(error, chunk_in_file[index]))
                    .map_err(&embed_stage)?;
                inputs.push(cut);
            }
            let located: Vec<(&Document, usize)> = group
                .iter()
                .map(|&index| (&docs_to_embed[index], chunk_in_file[index]))
                .collect();
            let mut embeddings = match isolation.as_deref_mut() {
                Some(isolation) => {
                    let attempts = if context.embedder.is_deterministic() {
                        1
                    } else {
                        context.config.embedder.max_retries.max(1)
                    };
                    embed_media_isolating(context.embedder, &inputs, attempts, isolation, &located)
                        .await
                        .map_err(|failure| match failure {
                            IsolatedFailure::Abort(error) => StageError {
                                stage: FileStage::Embed,
                                error,
                                counted: true,
                                abort: true,
                            },
                            IsolatedFailure::Chunk(error) => StageError {
                                stage: FileStage::Embed,
                                error,
                                counted: true,
                                abort: false,
                            },
                        })?
                }
                None => context
                    .embedder
                    .embed_media(&inputs)
                    .await
                    .map_err(&embed_stage)?,
            };
            if embeddings.len() != inputs.len() {
                return Err(embed_stage(MinSyncError::Embedding(format!(
                    "expected {} media embeddings, got {}",
                    inputs.len(),
                    embeddings.len()
                ))));
            }
            for (slot, embedding) in embeddings.iter_mut().enumerate() {
                if !is_finite_embedding(embedding) {
                    let (doc, chunk) = located[slot];
                    return Err(embed_stage(MinSyncError::Embedding(format!(
                        "media embedding for {} (chunk {}, document {}) contains non-finite values",
                        doc.path, chunk, doc.id
                    ))));
                }
            }
            result.embedding_api_calls += 1;
            result.embedded_texts += inputs.len();
            for (&index, embedding) in group.iter().zip(embeddings) {
                vectors.insert(docs_to_embed[index].content_hash.clone(), embedding);
            }
        }

        result.embeddings_reused += docs_to_embed.len() - total_newly_embedded;
        for (index, doc) in docs_to_embed.iter_mut().enumerate() {
            doc.embedding = vectors.get(&doc.content_hash).cloned().ok_or_else(|| {
                embed_stage(MinSyncError::Embedding(format!(
                    "missing embedding for {} (chunk {})",
                    doc.path, chunk_in_file[index]
                )))
            })?;
        }
    }

    if !purge.is_empty() {
        chunks_deleted += context
            .store
            .delete_by_filter(&path_filter(source_id, purge))
            .map_err(&store_stage)?;
    }
    if !reused.is_empty() {
        context.store.update(&reused).map_err(&store_stage)?;
    }
    if !docs_to_embed.is_empty() {
        context
            .store
            .insert_new(&docs_to_embed)
            .map_err(&store_stage)?;
    }

    // A removed file's rows go with the batch: nothing replaces them. (An edited
    // file's old rows stay until `sweep_stale_rows` runs, after its new rows are encoded.)
    if !delete_paths.is_empty() {
        chunks_deleted += context
            .store
            .delete_by_filter(&path_filter(source_id, delete_paths.to_vec()))
            .map_err(&store_stage)?;
    }

    result.chunks_updated += reused.len();
    result.chunks_added += docs_to_embed.len();
    result.chunks_deleted += chunks_deleted;
    result.chunks_truncated += truncated_total;
    Ok(())
}

/// Delete the old rows of files that were just re-indexed: rows of `paths` whose `seen_token`
/// is not this run's. Returns how many rows went.
///
/// This is the second half of replacing an edited file. The first half (`index_batch`) adds
/// the new rows; this one removes the old ones, and the caller runs it only once the new rows
/// have their sparse vectors, so that at every instant between the two writes the file
/// answers a sparse query with its old rows or its new ones, never with neither.
///
/// Idempotent, and safe to repeat after a crash: the old rows still carry the old token.
pub(super) fn sweep_stale_rows(
    store: &mut dyn VectorStore,
    source_id: &str,
    sync_token: &str,
    paths: Vec<String>,
) -> Result<usize> {
    if paths.is_empty() {
        return Ok(0);
    }
    store.delete_by_filter(&Filter::And(vec![
        Filter::Eq("source_id".to_string(), source_id.to_string()),
        Filter::In("path".to_string(), paths),
        Filter::Neq("seen_token".to_string(), sync_token.to_string()),
    ]))
}

fn is_finite_embedding(embedding: &[f32]) -> bool {
    embedding.iter().all(|value| value.is_finite())
}

/// Re-embed chunks whose vectors contain NaN/inf, one text per request.
///
/// Local GPU backends can emit non-finite values for a single chunk inside a
/// large batch without the input itself being invalid, so re-embedding it
/// alone usually yields a valid vector. Without this, one bad vector aborts
/// the whole sync at write time. Chunks that stay non-finite after
/// `max_retries` single-text attempts fail with the file path and chunk index
/// so the offending file can be inspected or excluded.
///
/// A deterministic in-process embedder (native) gets exactly one single-chunk
/// attempt, which rules out cross-batch padding effects; repeating the
/// identical forward pass on the same device would only burn more passes.
async fn repair_non_finite_embeddings(
    embedder: &dyn Embedder,
    texts: &[String],
    embeddings: &mut [Vec<f32>],
    max_retries: usize,
    located: &[(&Document, usize)],
) -> Result<()> {
    for index in 0..embeddings.len() {
        if is_finite_embedding(&embeddings[index]) {
            continue;
        }
        let (doc, chunk) = located[index];
        let path = doc.path.as_str();
        let attempt_limit = if embedder.is_deterministic() {
            1
        } else {
            max_retries.max(1)
        };
        let mut attempts = 0;
        while attempts < attempt_limit && !is_finite_embedding(&embeddings[index]) {
            attempts += 1;
            tracing::warn!(
                path,
                chunk_index = chunk,
                attempt = attempts,
                "embedding contains non-finite values; re-embedding chunk alone"
            );
            embeddings[index] = embedder.embed_single(&texts[index]).await?;
        }
        if !is_finite_embedding(&embeddings[index]) {
            return Err(MinSyncError::Embedding(format!(
                "embedding for {path} (chunk {chunk}, document {}) contains non-finite values after {attempts} single-chunk retries",
                doc.id
            )));
        }
    }
    Ok(())
}

fn estimate_tokens(text: &str) -> usize {
    let ascii_count = text.chars().filter(|char| char.is_ascii()).count();
    let non_ascii_count = text.chars().count() - ascii_count;
    ascii_count / 4 + non_ascii_count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_estimate_tokens_ascii() {
        assert_eq!(estimate_tokens("abcdefgh"), 2);
    }

    #[test]
    fn test_estimate_tokens_korean() {
        let text = "안녕하세요";
        assert_eq!(estimate_tokens(text), text.chars().count());
    }

    #[test]
    fn test_estimate_tokens_mixed_ascii_and_non_ascii() {
        assert_eq!(estimate_tokens("abcdefgh한글"), 4);
    }
}
