use crate::cli::{QueryMode, Retrievers};
use crate::config::Config;
use crate::embedder::Embedder;
use crate::error::{MinSyncError, Result};
use crate::sparse::SparseEncoder;
use crate::state::{Cursor, Transaction};
use crate::types::QueryResult;
use crate::vectorstore::{Filter, QueryHit, VectorStore};
use std::path::Path;

/// Refuse a dense search against vectors another embedder built.
///
/// The stored vectors and the query vector must come from the same model;
/// otherwise every score is meaningless (and, at another width, the store
/// would answer with its own dimension error instead of the cause). Sparse
/// search does not use dense vectors and is never refused here. Callers that
/// open the store themselves run this first, before it can object.
pub fn ensure_dense_matches(minsync_dir: &Path, config: &Config) -> Result<()> {
    let wanted = crate::embedder_identity::EmbedderIdentity::from_config(config)?;
    refuse_if_changed(minsync_dir, &wanted)
}

/// The same check against the embedder that will embed the query.
fn ensure_dense_matches_embedder(
    minsync_dir: &Path,
    config: &Config,
    embedder: &dyn Embedder,
) -> Result<()> {
    let wanted = crate::embedder_identity::EmbedderIdentity::of(config, embedder)?;
    refuse_if_changed(minsync_dir, &wanted)
}

fn refuse_if_changed(
    minsync_dir: &Path,
    wanted: &crate::embedder_identity::EmbedderIdentity,
) -> Result<()> {
    let cursor_path = minsync_dir.join("cursor.json");
    if !cursor_path.exists() {
        return Ok(());
    }
    match Cursor::load(&cursor_path)?.embedder_difference(wanted) {
        Some(why) => Err(MinSyncError::EmbedderChanged { why }),
        None => Ok(()),
    }
}

/// Search the index using a legacy [`QueryMode`] shorthand.
/// See [`query_with_retrievers`] for arbitrary on/off combinations of
/// `vector`, `sparse`, and `bm25`.
#[allow(clippy::too_many_arguments)]
pub async fn query(
    minsync_dir: &Path,
    text: &str,
    k: usize,
    embedder: &dyn Embedder,
    encoder: Option<&dyn SparseEncoder>,
    store: &dyn VectorStore,
    filter_expr: Option<&str>,
    mode: QueryMode,
) -> Result<Vec<QueryResult>> {
    query_with_retrievers(
        minsync_dir,
        text,
        k,
        embedder,
        encoder,
        store,
        filter_expr,
        mode.to_retrievers(),
    )
    .await
}

/// Search the index with any non-empty subset of `{vector, sparse, bm25}`
/// toggled on independently.
///
/// - When a single retriever is active, results carry its raw score directly.
/// - When two or more retrievers are active, results are combined via
///   reciprocal rank fusion (RRF, k=60) and also report every active
///   retriever's individual `*_rank` and raw `*_score` for downstream LTR
///   reranking.
/// - A requested retriever that is unavailable is an error, never a silent
///   fallback to another retriever.
#[allow(clippy::too_many_arguments)]
pub async fn query_with_retrievers(
    minsync_dir: &Path,
    text: &str,
    k: usize,
    embedder: &dyn Embedder,
    encoder: Option<&dyn SparseEncoder>,
    store: &dyn VectorStore,
    filter_expr: Option<&str>,
    retrievers: Retrievers,
) -> Result<Vec<QueryResult>> {
    if text.trim().is_empty() {
        return Err(MinSyncError::EmptyQuery);
    }
    if retrievers.count() == 0 {
        return Err(MinSyncError::Config(
            "at least one retriever (--vector, --sparse, or --bm25) must be enabled".into(),
        ));
    }

    let config = Config::load(&minsync_dir.join("config.toml"))?;
    let index = IndexedBy::load(minsync_dir, &config)?;
    if retrievers.vector {
        ensure_dense_matches_embedder(minsync_dir, &config, embedder)?;
    }

    let mut filters = vec![Filter::Eq(
        "source_id".to_string(),
        index.source_id().to_string(),
    )];
    if let Some(expr) = filter_expr {
        if !expr.trim().is_empty() {
            return Err(MinSyncError::Other(
                "filter expressions are not supported yet".to_string(),
            ));
        }
    }

    let filter = Filter::And(std::mem::take(&mut filters));
    let index_state = store.index_state()?;
    let bm25_lang = config.bm25.language.as_str();
    let multi = retrievers.count() > 1;
    let fetch_k = if multi { k.saturating_mul(4).max(k) } else { k };

    let vector_hits = if retrievers.vector {
        let query_vec = embedder.embed_query(text).await?;
        Some(store.query(&query_vec, Some(&filter), fetch_k)?)
    } else {
        None
    };
    let sparse_hits = if retrievers.sparse {
        Some(sparse_hits(&index, encoder, store, text, &filter, fetch_k).await?)
    } else {
        None
    };
    let bm25_hits = if retrievers.bm25 {
        Some(store.query_bm25(text, bm25_lang, Some(&filter), fetch_k)?)
    } else {
        None
    };

    let hits: Vec<FusedHit> = if multi {
        fuse_rankings(vector_hits, sparse_hits, bm25_hits, k)
    } else if let Some(list) = vector_hits {
        list.into_iter()
            .enumerate()
            .map(|(rank, hit)| {
                let s = hit.score;
                FusedHit {
                    hit,
                    vector_rank: Some(rank + 1),
                    sparse_rank: None,
                    bm25_rank: None,
                    vector_score: Some(s),
                    sparse_score: None,
                    bm25_score: None,
                }
            })
            .collect()
    } else if let Some(list) = sparse_hits {
        list.into_iter()
            .enumerate()
            .map(|(rank, hit)| {
                let s = hit.score;
                FusedHit {
                    hit,
                    vector_rank: None,
                    sparse_rank: Some(rank + 1),
                    bm25_rank: None,
                    vector_score: None,
                    sparse_score: Some(s),
                    bm25_score: None,
                }
            })
            .collect()
    } else if let Some(list) = bm25_hits {
        list.into_iter()
            .enumerate()
            .map(|(rank, hit)| {
                let s = hit.score;
                FusedHit {
                    hit,
                    vector_rank: None,
                    sparse_rank: None,
                    bm25_rank: Some(rank + 1),
                    vector_score: None,
                    sparse_score: None,
                    bm25_score: Some(s),
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    Ok(hits
        .into_iter()
        .enumerate()
        .map(|(i, fused)| QueryResult {
            doc_id: fused.hit.doc_id,
            path: fused.hit.path,
            heading_path: fused.hit.heading_path,
            chunk_type: fused.hit.chunk_type,
            text: fused.hit.text,
            score: fused.hit.score,
            content_commit: fused.hit.content_hash,
            rank: i + 1,
            mode: retrievers.label().to_string(),
            vector_rank: fused.vector_rank,
            sparse_rank: fused.sparse_rank,
            bm25_rank: fused.bm25_rank,
            vector_score: fused.vector_score,
            sparse_score: fused.sparse_score,
            bm25_score: fused.bm25_score,
            index_state: index_state.clone(),
        })
        .collect())
}

/// Which run the stored rows can be trusted from.
enum IndexedBy {
    /// A sync completed; its cursor says what every row was built with.
    Sync(Box<Cursor>),
    /// The first sync is running or was interrupted. Every batch it commits
    /// (dense rows and their sparse vectors) is final, so the rows stored so
    /// far answer queries; files not reached yet are simply not found.
    FirstSync { source_id: String },
}

impl IndexedBy {
    fn load(minsync_dir: &Path, config: &Config) -> Result<Self> {
        let cursor_path = minsync_dir.join("cursor.json");
        if cursor_path.exists() {
            return Ok(Self::Sync(Box::new(Cursor::load(&cursor_path)?)));
        }
        let txn_path = minsync_dir.join("txn.json");
        if txn_path.exists() && Transaction::load(&txn_path)?.source_id == config.source_id {
            return Ok(Self::FirstSync {
                source_id: config.source_id.clone(),
            });
        }
        Err(MinSyncError::NeverSynced)
    }

    fn source_id(&self) -> &str {
        match self {
            Self::Sync(cursor) => &cursor.source_id,
            Self::FirstSync { source_id } => source_id,
        }
    }
}

/// Top sparse hits for `text`, or why the index cannot answer a sparse query.
///
/// Scores from different models are not comparable, and a row without a
/// vector from the configured model can never be found, so a cursor whose
/// `sparse_id` is not the encoder's model means the last sync did not leave
/// the whole index encoded by it. During a first sync only rows the
/// configured model encoded match, which are exactly the committed batches.
async fn sparse_hits(
    index: &IndexedBy,
    encoder: Option<&dyn SparseEncoder>,
    store: &dyn VectorStore,
    text: &str,
    filter: &Filter,
    k: usize,
) -> Result<Vec<QueryHit>> {
    let encoder = encoder.ok_or_else(|| {
        MinSyncError::Config(
            "sparse search needs a sparse encoder, but none is configured (`sparse.id = \"none\"`); \
             use `--mode bm25` or `--mode vector-bm25`, or configure `[sparse]`"
                .into(),
        )
    })?;
    let indexed = match index {
        IndexedBy::Sync(cursor) => cursor.sparse_id.as_deref(),
        IndexedBy::FirstSync { .. } => Some(encoder.id()),
    };
    match indexed {
        Some(indexed) if indexed == encoder.id() => {}
        Some(indexed) => {
            return Err(MinSyncError::SparseNotReady(format!(
                "the index was encoded with `{indexed}`, the configured model is `{}`",
                encoder.id()
            )))
        }
        None => {
            return Err(MinSyncError::SparseNotReady(
                "no sparse vectors have been built for this index".to_string(),
            ))
        }
    }
    let vector = encoder.encode_query(text).await?;
    store.query_sparse(encoder.id(), &vector, Some(filter), k)
}

struct FusedHit {
    hit: QueryHit,
    vector_rank: Option<usize>,
    sparse_rank: Option<usize>,
    bm25_rank: Option<usize>,
    vector_score: Option<f32>,
    sparse_score: Option<f32>,
    bm25_score: Option<f32>,
}

#[derive(Clone, Copy)]
enum Channel {
    Vector,
    Sparse,
    Bm25,
}

fn is_dense_only_chunk_type(chunk_type: &str) -> bool {
    matches!(chunk_type, "image" | "audio" | "video")
}

fn fuse_rankings(
    vector_hits: Option<Vec<QueryHit>>,
    sparse_hits: Option<Vec<QueryHit>>,
    bm25_hits: Option<Vec<QueryHit>>,
    topk: usize,
) -> Vec<FusedHit> {
    use std::collections::HashMap;

    const RRF_K: f32 = 60.0;
    // Count how many retrieval channels actually returned candidates for this query.
    // Direct multimodal media rows (`chunk_type` in `image | audio | video`) intentionally store
    // empty text and empty sparse vectors so filenames cannot skew hybrid search; they are
    // structurally eligible only in `Channel::Vector`. Without eligible-channel scaling, even
    // Vector #1 (`1/61`) loses to a mediocre text chunk at Vector #60 + Sparse #60 (`2/120`).
    let active_channels = [
        vector_hits.as_ref().is_some_and(|hits| !hits.is_empty()),
        sparse_hits.as_ref().is_some_and(|hits| !hits.is_empty()),
        bm25_hits.as_ref().is_some_and(|hits| !hits.is_empty()),
    ]
    .into_iter()
    .filter(|&present| present)
    .count()
    .max(1) as f32;

    let mut fused: HashMap<String, FusedHit> = HashMap::new();
    for (channel, hits) in [
        (Channel::Vector, vector_hits),
        (Channel::Sparse, sparse_hits),
        (Channel::Bm25, bm25_hits),
    ] {
        let Some(hits) = hits else { continue };
        for (rank_idx, mut hit) in hits.into_iter().enumerate() {
            let raw_score = hit.score;
            let contribution = 1.0 / (RRF_K + rank_idx as f32 + 1.0);
            let rank = rank_idx + 1;
            match fused.get_mut(&hit.doc_id) {
                Some(existing) => {
                    existing.hit.score += contribution;
                    match channel {
                        Channel::Vector => {
                            existing.vector_rank = Some(rank);
                            existing.vector_score = Some(raw_score);
                        }
                        Channel::Sparse => {
                            existing.sparse_rank = Some(rank);
                            existing.sparse_score = Some(raw_score);
                        }
                        Channel::Bm25 => {
                            existing.bm25_rank = Some(rank);
                            existing.bm25_score = Some(raw_score);
                        }
                    }
                }
                None => {
                    hit.score = contribution;
                    let entry = FusedHit {
                        vector_rank: matches!(channel, Channel::Vector).then_some(rank),
                        sparse_rank: matches!(channel, Channel::Sparse).then_some(rank),
                        bm25_rank: matches!(channel, Channel::Bm25).then_some(rank),
                        vector_score: matches!(channel, Channel::Vector).then_some(raw_score),
                        sparse_score: matches!(channel, Channel::Sparse).then_some(raw_score),
                        bm25_score: matches!(channel, Channel::Bm25).then_some(raw_score),
                        hit,
                    };
                    fused.insert(entry.hit.doc_id.clone(), entry);
                }
            }
        }
    }
    if active_channels > 1.0 {
        for entry in fused.values_mut() {
            if is_dense_only_chunk_type(&entry.hit.chunk_type)
                && entry.vector_rank.is_some()
                && entry.sparse_rank.is_none()
                && entry.bm25_rank.is_none()
            {
                entry.hit.score *= active_channels;
            }
        }
    }
    let mut hits: Vec<_> = fused.into_values().collect();
    hits.sort_by(|left, right| {
        right
            .hit
            .score
            .partial_cmp(&left.hit.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.hit.doc_id.cmp(&right.hit.doc_id))
    });
    hits.truncate(topk);
    hits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::sparse::SparseVector;
    use crate::state::Cursor;
    use crate::vectorstore::memory::InMemoryStore;
    use crate::vectorstore::Document;
    use async_trait::async_trait;
    use tempfile::TempDir;

    struct MockEmbedder;

    #[async_trait::async_trait]
    impl Embedder for MockEmbedder {
        fn id(&self) -> &str {
            "mock"
        }

        async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|text| match text.as_str() {
                    "search text" => vec![1.0, 0.0, 0.0, 0.0],
                    "mid text" => vec![0.7, 0.7, 0.0, 0.0],
                    _ => vec![0.0, 1.0, 0.0, 0.0],
                })
                .collect())
        }
    }

    struct SentinelEmbedder;

    const SENTINEL_EMBED_VEC: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
    const SENTINEL_QUERY_VEC: [f32; 4] = [0.0, 1.0, 0.0, 0.0];

    #[async_trait::async_trait]
    impl Embedder for SentinelEmbedder {
        fn id(&self) -> &str {
            "sentinel"
        }

        async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| SENTINEL_EMBED_VEC.to_vec()).collect())
        }

        async fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            Ok(SENTINEL_QUERY_VEC.to_vec())
        }
    }

    fn write_query_state(dir: &TempDir, source_id: &str) {
        write_query_state_for(dir, source_id, "mock");
    }

    /// A finished index whose dense vectors `model` built (the id the
    /// embedder passed to `query` reports).
    fn write_query_state_for(dir: &TempDir, source_id: &str, model: &str) {
        let minsync_dir = dir.path().join(".minsync");
        std::fs::create_dir_all(&minsync_dir).expect("create .minsync");

        let config = Config::default_for(source_id);
        config
            .save(&minsync_dir.join("config.toml"))
            .expect("save config");
        let mut identity =
            crate::embedder_identity::EmbedderIdentity::from_config(&config).expect("identity");
        identity.model = model.to_string();
        Cursor {
            source_id: source_id.to_string(),
            last_synced_at: "2026-05-28T00:00:00Z".to_string(),
            manifest_hash: "sha256:abc".to_string(),
            chunk_schema_id: "schema-1".to_string(),
            embedder_id: identity.model.clone(),
            embedder: Some(identity),
            collection_path: "store".to_string(),
            sparse_id: Some("fake/sparse".to_string()),
            bm25_language: Some("multilingual".to_string()),
        }
        .save(&minsync_dir.join("cursor.json"))
        .expect("save cursor");
    }

    fn doc(id: &str, source_id: &str, path: &str, embedding: Vec<f32>) -> Document {
        Document {
            id: id.to_string(),
            embedding,
            text: format!("text {id}"),
            source_id: source_id.to_string(),
            path: path.to_string(),
            chunk_schema_id: "schema-1".to_string(),
            chunk_type: "text".to_string(),
            heading_path: format!("heading {id}"),
            content_hash: format!("hash-{id}"),
            seen_token: "token".to_string(),
        }
    }

    #[tokio::test]
    async fn test_query_returns_results() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let minsync_dir = dir.path().join(".minsync");
        let mut store = InMemoryStore::new();
        let embedder = MockEmbedder;
        let source_id = "source-1";
        write_query_state(&dir, source_id);

        let query_vec = embedder
            .embed_single("search text")
            .await
            .expect("embed query");
        store
            .upsert(&[
                doc("a", source_id, "a.txt", vec![0.0, 1.0, 0.0, 0.0]),
                doc("b", source_id, "b.txt", query_vec.clone()),
                doc("c", source_id, "c.txt", vec![0.7, 0.7, 0.0, 0.0]),
            ])
            .expect("upsert docs");

        let results = query(
            &minsync_dir,
            "search text",
            3,
            &embedder,
            None,
            &store,
            None,
            QueryMode::Vector,
        )
        .await
        .expect("query succeeds");

        assert_eq!(results.len(), 3);
        assert_eq!(results[0].doc_id, "b");
        assert_eq!(results[0].rank, 1);
        assert!(results[0].score >= results[1].score);
        assert!(results[1].score >= results[2].score);
    }

    #[tokio::test]
    async fn test_query_empty_text() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let minsync_dir = dir.path().join(".minsync");
        std::fs::create_dir_all(&minsync_dir).expect("create .minsync");

        let embedder = MockEmbedder;
        let store = InMemoryStore::new();

        let result = query(
            &minsync_dir,
            "",
            5,
            &embedder,
            None,
            &store,
            None,
            QueryMode::Vector,
        )
        .await;

        assert!(matches!(result, Err(MinSyncError::EmptyQuery)));
    }

    #[tokio::test]
    async fn test_query_never_synced() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let minsync_dir = dir.path().join(".minsync");
        std::fs::create_dir_all(&minsync_dir).expect("create .minsync");
        Config::default_for("source-1")
            .save(&minsync_dir.join("config.toml"))
            .expect("save config");

        let embedder = MockEmbedder;
        let store = InMemoryStore::new();

        let result = query(
            &minsync_dir,
            "search text",
            5,
            &embedder,
            None,
            &store,
            None,
            QueryMode::Vector,
        )
        .await;

        let err = result.expect_err("query without cursor fails");
        assert!(matches!(err, MinSyncError::NeverSynced));
        assert!(
            err.to_string().contains("minsync sync --full"),
            "error must name the command that resolves the state, got: {err}"
        );
    }

    /// A first sync that is still running (or was interrupted): config and
    /// transaction, no cursor yet.
    fn write_initial_sync_state(dir: &TempDir, source_id: &str) {
        let minsync_dir = dir.path().join(".minsync");
        std::fs::create_dir_all(&minsync_dir).expect("create .minsync");
        Config::default_for(source_id)
            .save(&minsync_dir.join("config.toml"))
            .expect("save config");
        crate::state::Transaction::new(source_id, "token", None, "sha256:to")
            .save(&minsync_dir.join("txn.json"))
            .expect("save txn");
    }

    #[tokio::test]
    async fn a_first_sync_in_progress_answers_from_its_committed_batches() {
        let dir = tempfile::tempdir().unwrap();
        write_initial_sync_state(&dir, "source-1");
        let minsync_dir = dir.path().join(".minsync");
        let mut store = sparse_store("source-1");
        store
            .upsert(&[doc(
                "foreign",
                "other-source",
                "x.txt",
                vec![1.0, 0.0, 0.0, 0.0],
            )])
            .unwrap();
        store
            .set_sparse(
                "fake/sparse",
                &[("foreign".to_string(), term_vector("t1").unwrap())],
            )
            .unwrap();
        let encoder = FakeSparse("fake/sparse");

        for mode in [QueryMode::Vector, QueryMode::Sparse, QueryMode::Hybrid] {
            let results = query(
                &minsync_dir,
                "t1 t2",
                5,
                &MockEmbedder,
                Some(&encoder),
                &store,
                None,
                mode,
            )
            .await
            .unwrap_or_else(|error| panic!("{mode:?} during the first sync: {error}"));
            assert!(!results.is_empty(), "{mode:?}");
            assert!(
                results.iter().all(|r| r.doc_id != "foreign"),
                "{mode:?} leaked another source: {results:?}"
            );
        }

        let sparse = query(
            &minsync_dir,
            "t1 t2",
            5,
            &MockEmbedder,
            Some(&encoder),
            &store,
            None,
            QueryMode::Sparse,
        )
        .await
        .unwrap();
        let ids: Vec<&str> = sparse.iter().map(|r| r.doc_id.as_str()).collect();
        assert_eq!(ids, vec!["b", "a"]);
    }

    #[tokio::test]
    async fn a_transaction_of_another_source_does_not_make_the_index_queryable() {
        let dir = tempfile::tempdir().unwrap();
        write_initial_sync_state(&dir, "stale-source");
        let minsync_dir = dir.path().join(".minsync");
        Config::default_for("source-1")
            .save(&minsync_dir.join("config.toml"))
            .unwrap();

        let error = query(
            &minsync_dir,
            "search text",
            5,
            &MockEmbedder,
            None,
            &sparse_store("source-1"),
            None,
            QueryMode::Vector,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, MinSyncError::NeverSynced), "{error}");
    }

    #[tokio::test]
    async fn test_query_empty_store() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let minsync_dir = dir.path().join(".minsync");
        std::fs::create_dir_all(&minsync_dir).expect("create .minsync");
        write_query_state(&dir, "source-1");

        let embedder = MockEmbedder;
        let store = InMemoryStore::new();

        let results = query(
            &minsync_dir,
            "search text",
            5,
            &embedder,
            None,
            &store,
            None,
            QueryMode::Vector,
        )
        .await
        .expect("query succeeds");

        assert!(results.is_empty());
    }

    #[tokio::test]
    async fn test_query_uses_embed_query() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let minsync_dir = dir.path().join(".minsync");
        let mut store = InMemoryStore::new();
        let embedder = SentinelEmbedder;
        let source_id = "source-1";
        write_query_state_for(&dir, source_id, "sentinel");

        store
            .upsert(&[
                doc("embed", source_id, "embed.txt", SENTINEL_EMBED_VEC.to_vec()),
                doc("query", source_id, "query.txt", SENTINEL_QUERY_VEC.to_vec()),
            ])
            .expect("upsert docs");

        let results = query(
            &minsync_dir,
            "search text",
            2,
            &embedder,
            None,
            &store,
            None,
            QueryMode::Vector,
        )
        .await
        .expect("query succeeds");

        assert_eq!(results[0].doc_id, "query");
    }

    /// Encodes a query as the terms named by its words: `t3` is term 3.
    struct FakeSparse(&'static str);

    #[async_trait]
    impl SparseEncoder for FakeSparse {
        fn id(&self) -> &str {
            self.0
        }
        async fn encode(&self, texts: &[String]) -> Result<Vec<SparseVector>> {
            texts.iter().map(|t| term_vector(t)).collect()
        }
        async fn encode_query(&self, text: &str) -> Result<SparseVector> {
            term_vector(text)
        }
    }

    fn term_vector(text: &str) -> Result<SparseVector> {
        Ok(SparseVector::from_pairs(
            text.split_whitespace().filter_map(|w| {
                w.strip_prefix('t')?
                    .parse::<u32>()
                    .ok()
                    .map(|term| (term, 1.0))
            }),
        ))
    }

    /// Rows a, b, c with sparse vectors a:{1}, b:{1,2}, c:{9} and dense
    /// vectors that rank c first, then b, then a for the query "search text".
    fn sparse_store(source_id: &str) -> InMemoryStore {
        let mut store = InMemoryStore::new();
        store
            .upsert(&[
                doc("a", source_id, "a.txt", vec![0.0, 1.0, 0.0, 0.0]),
                doc("b", source_id, "b.txt", vec![0.7, 0.7, 0.0, 0.0]),
                doc("c", source_id, "c.txt", vec![1.0, 0.0, 0.0, 0.0]),
            ])
            .unwrap();
        store
            .set_sparse(
                "fake/sparse",
                &[
                    ("a".to_string(), term_vector("t1").unwrap()),
                    ("b".to_string(), term_vector("t1 t2").unwrap()),
                    ("c".to_string(), term_vector("t9").unwrap()),
                ],
            )
            .unwrap();
        store
    }

    #[tokio::test]
    async fn sparse_mode_ranks_by_inner_product_and_reports_sparse_rank() {
        let dir = tempfile::tempdir().unwrap();
        write_query_state(&dir, "source-1");
        let store = sparse_store("source-1");
        let encoder = FakeSparse("fake/sparse");

        let results = query(
            &dir.path().join(".minsync"),
            "t1 t2",
            5,
            &MockEmbedder,
            Some(&encoder),
            &store,
            None,
            QueryMode::Sparse,
        )
        .await
        .unwrap();

        let ids: Vec<&str> = results.iter().map(|r| r.doc_id.as_str()).collect();
        assert_eq!(ids, vec!["b", "a"], "c shares no term and must not appear");
        assert_eq!(results[0].mode, "sparse");
        assert_eq!(results[0].sparse_rank, Some(1));
        assert_eq!(results[0].vector_rank, None);
        assert_eq!(results[0].score, 2.0);
        let json = serde_json::to_value(&results[0]).unwrap();
        assert_eq!(json["sparse_rank"], 1);
        assert!(json.get("bm25_rank").is_none());
        assert!(json.get("vector_rank").is_none());
    }

    #[tokio::test]
    async fn sparse_mode_never_calls_the_dense_embedder() {
        struct Forbidden;
        #[async_trait]
        impl Embedder for Forbidden {
            fn id(&self) -> &str {
                "forbidden"
            }
            async fn embed(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>> {
                panic!("sparse search must not embed");
            }
        }
        let dir = tempfile::tempdir().unwrap();
        write_query_state(&dir, "source-1");
        let store = sparse_store("source-1");

        let results = query(
            &dir.path().join(".minsync"),
            "t1",
            5,
            &Forbidden,
            Some(&FakeSparse("fake/sparse")),
            &store,
            None,
            QueryMode::Sparse,
        )
        .await
        .unwrap();

        assert_eq!(results.len(), 2);
    }

    #[tokio::test]
    async fn hybrid_fuses_both_rankings_and_credits_each_source() {
        let dir = tempfile::tempdir().unwrap();
        write_query_state(&dir, "source-1");
        let store = sparse_store("source-1");

        // Dense query "search text" = [1,0,0,0]: ranks c, b, a.
        // Sparse query "t1 t2": ranks b, a.  b is in both near the top.
        let results = query(
            &dir.path().join(".minsync"),
            "search text",
            3,
            &MockEmbedder,
            Some(&TextToTerms),
            &store,
            None,
            QueryMode::Hybrid,
        )
        .await
        .unwrap();

        let by_id: std::collections::HashMap<&str, &QueryResult> =
            results.iter().map(|r| (r.doc_id.as_str(), r)).collect();
        assert_eq!(by_id["c"].vector_rank, Some(1));
        assert_eq!(by_id["c"].sparse_rank, None);
        assert_eq!(by_id["b"].vector_rank, Some(2));
        assert_eq!(by_id["b"].sparse_rank, Some(1));
        assert_eq!(by_id["a"].sparse_rank, Some(2));
        assert_eq!(results[0].doc_id, "b", "present in both lists wins");
        assert!(results.iter().all(|r| r.mode == "hybrid"));
        assert!(results.windows(2).all(|w| w[0].score >= w[1].score));
    }

    /// Maps the dense query text onto fixed sparse terms.
    struct TextToTerms;

    #[async_trait]
    impl SparseEncoder for TextToTerms {
        fn id(&self) -> &str {
            "fake/sparse"
        }
        async fn encode(&self, _texts: &[String]) -> Result<Vec<SparseVector>> {
            Ok(Vec::new())
        }
        async fn encode_query(&self, _text: &str) -> Result<SparseVector> {
            term_vector("t1 t2")
        }
    }

    #[tokio::test]
    async fn sparse_search_without_an_encoder_is_an_error_not_a_fallback() {
        let dir = tempfile::tempdir().unwrap();
        write_query_state(&dir, "source-1");
        let store = sparse_store("source-1");

        for mode in [QueryMode::Sparse, QueryMode::Hybrid] {
            let error = query(
                &dir.path().join(".minsync"),
                "t1",
                5,
                &MockEmbedder,
                None,
                &store,
                None,
                mode,
            )
            .await
            .unwrap_err();
            assert!(matches!(error, MinSyncError::Config(_)), "{error}");
        }
    }

    #[tokio::test]
    async fn an_index_built_by_another_model_or_none_is_refused_with_the_fix() {
        let dir = tempfile::tempdir().unwrap();
        write_query_state(&dir, "source-1");
        let store = sparse_store("source-1");

        let other = query(
            &dir.path().join(".minsync"),
            "t1",
            5,
            &MockEmbedder,
            Some(&FakeSparse("new/model")),
            &store,
            None,
            QueryMode::Sparse,
        )
        .await
        .unwrap_err();
        assert!(matches!(other, MinSyncError::SparseNotReady(_)));
        let message = other.to_string();
        assert!(
            message.contains("fake/sparse") && message.contains("new/model"),
            "{message}"
        );
        assert!(message.contains("minsync sync"), "{message}");

        // A cursor with no sparse model at all (a BM25-era index).
        let minsync_dir = dir.path().join(".minsync");
        let mut cursor = Cursor::load(&minsync_dir.join("cursor.json")).unwrap();
        cursor.sparse_id = None;
        cursor.save(&minsync_dir.join("cursor.json")).unwrap();
        let none = query(
            &minsync_dir,
            "t1",
            5,
            &MockEmbedder,
            Some(&FakeSparse("fake/sparse")),
            &store,
            None,
            QueryMode::Hybrid,
        )
        .await
        .unwrap_err();
        assert!(matches!(none, MinSyncError::SparseNotReady(_)), "{none}");
        assert!(none.to_string().contains("minsync sync"));
    }

    #[tokio::test]
    async fn dense_search_is_refused_when_the_embedder_changed_but_sparse_is_not() {
        let dir = tempfile::tempdir().unwrap();
        write_query_state_for(&dir, "source-1", "built-by-other");
        let minsync_dir = dir.path().join(".minsync");
        let store = sparse_store("source-1");

        for mode in [QueryMode::Vector, QueryMode::Hybrid] {
            let error = query(
                &minsync_dir,
                "t1",
                3,
                &MockEmbedder,
                Some(&FakeSparse("fake/sparse")),
                &store,
                None,
                mode,
            )
            .await
            .unwrap_err();
            assert!(
                matches!(error, MinSyncError::EmbedderChanged { .. }),
                "{error}"
            );
            assert!(error.to_string().contains("built-by-other"), "{error}");
        }
        let sparse = query(
            &minsync_dir,
            "t1",
            3,
            &MockEmbedder,
            Some(&FakeSparse("fake/sparse")),
            &store,
            None,
            QueryMode::Sparse,
        )
        .await;
        assert!(sparse.is_ok(), "{sparse:?}");
    }

    #[test]
    fn a_cursor_from_before_identities_is_judged_by_its_model_alone() {
        let dir = tempfile::tempdir().unwrap();
        write_query_state_for(&dir, "source-1", "Qwen/Qwen3-Embedding-0.6B");
        let minsync_dir = dir.path().join(".minsync");
        let config = Config::load(&minsync_dir.join("config.toml")).unwrap();
        let mut cursor = Cursor::load(&minsync_dir.join("cursor.json")).unwrap();
        cursor.embedder = None;
        // Written by an older minsync, with the provider prefix kept.
        cursor.embedder_id = format!("native:{}", cursor.embedder_id);
        cursor.save(&minsync_dir.join("cursor.json")).unwrap();
        ensure_dense_matches(&minsync_dir, &config).expect("same model, prefix ignored");

        cursor.embedder_id = "other/model".to_string();
        cursor.save(&minsync_dir.join("cursor.json")).unwrap();
        assert!(matches!(
            ensure_dense_matches(&minsync_dir, &config),
            Err(MinSyncError::EmbedderChanged { .. })
        ));
    }

    #[tokio::test]
    async fn vector_mode_does_not_need_the_sparse_index() {
        let dir = tempfile::tempdir().unwrap();
        write_query_state(&dir, "source-1");
        let minsync_dir = dir.path().join(".minsync");
        let mut cursor = Cursor::load(&minsync_dir.join("cursor.json")).unwrap();
        cursor.sparse_id = None;
        cursor.save(&minsync_dir.join("cursor.json")).unwrap();
        let store = sparse_store("source-1");

        let results = query(
            &minsync_dir,
            "search text",
            3,
            &MockEmbedder,
            None,
            &store,
            None,
            QueryMode::Vector,
        )
        .await
        .unwrap();

        assert_eq!(results.len(), 3);
    }

    #[tokio::test]
    async fn queries_only_see_rows_of_the_cursor_source() {
        let dir = tempfile::tempdir().unwrap();
        write_query_state(&dir, "source-1");
        let mut store = sparse_store("other-source");
        store
            .upsert(&[doc(
                "mine",
                "source-1",
                "mine.txt",
                vec![1.0, 0.0, 0.0, 0.0],
            )])
            .unwrap();
        store
            .set_sparse(
                "fake/sparse",
                &[("mine".to_string(), term_vector("t1").unwrap())],
            )
            .unwrap();

        let results = query(
            &dir.path().join(".minsync"),
            "t1",
            5,
            &MockEmbedder,
            Some(&FakeSparse("fake/sparse")),
            &store,
            None,
            QueryMode::Sparse,
        )
        .await
        .unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].doc_id, "mine");
    }

    #[tokio::test]
    async fn bm25_and_multi_retriever_fusion_modes_emit_per_retriever_ltr_features() {
        let dir = tempfile::tempdir().unwrap();
        write_query_state(&dir, "source-1");
        let minsync_dir = dir.path().join(".minsync");

        let mut store = InMemoryStore::new();
        let make_doc = |id: &str, text: &str, emb: Vec<f32>| Document {
            id: id.to_string(),
            embedding: emb,
            text: text.to_string(),
            source_id: "source-1".to_string(),
            path: format!("{id}.md"),
            chunk_schema_id: "schema-1".to_string(),
            chunk_type: "text".to_string(),
            heading_path: String::new(),
            content_hash: format!("h-{id}"),
            seen_token: "t".to_string(),
        };
        store
            .upsert(&[
                make_doc("d_vec", "t1 semantic match", vec![0.0, 1.0, 0.0, 0.0]),
                make_doc("d_both", "t1 t2 t1 t2 bm25", vec![0.7, 0.7, 0.0, 0.0]),
                make_doc(
                    "d_bm25",
                    "t1 t2 exact lexical hit",
                    vec![1.0, 0.0, 0.0, 0.0],
                ),
            ])
            .unwrap();
        store
            .set_sparse(
                "fake/sparse",
                &[
                    ("d_vec".to_string(), term_vector("t1").unwrap()),
                    ("d_both".to_string(), term_vector("t1 t2").unwrap()),
                    ("d_bm25".to_string(), term_vector("t9").unwrap()),
                ],
            )
            .unwrap();

        let encoder = FakeSparse("fake/sparse");

        // 1. Pure BM25 mode: no dense or sparse needed.
        let bm25 = query(
            &minsync_dir,
            "t1 t2",
            5,
            &crate::embedder::SparseOnlyEmbedder,
            None,
            &store,
            None,
            QueryMode::Bm25,
        )
        .await
        .unwrap();
        assert_eq!(bm25.len(), 3);
        assert_eq!(bm25[0].mode, "bm25");
        assert_eq!(bm25[0].bm25_rank, Some(1));
        assert!(bm25[0].bm25_score.unwrap() > 0.0);
        assert!(bm25[0].vector_rank.is_none());
        assert!(bm25[0].sparse_rank.is_none());

        // 2. vector + bm25: no sparse encoder needed.
        let vb = query_with_retrievers(
            &minsync_dir,
            "t1 t2",
            5,
            &MockEmbedder,
            None,
            &store,
            None,
            Retrievers {
                vector: true,
                sparse: false,
                bm25: true,
            },
        )
        .await
        .unwrap();
        assert_eq!(vb[0].mode, "vector+bm25");
        assert!(vb
            .iter()
            .all(|r| r.sparse_rank.is_none() && r.sparse_score.is_none()));
        assert!(vb
            .iter()
            .any(|r| r.vector_rank.is_some() && r.bm25_rank.is_some()));

        // 3. sparse + bm25: no dense embedder needed.
        let sb = query_with_retrievers(
            &minsync_dir,
            "t1 t2",
            5,
            &crate::embedder::SparseOnlyEmbedder,
            Some(&encoder),
            &store,
            None,
            Retrievers {
                vector: false,
                sparse: true,
                bm25: true,
            },
        )
        .await
        .unwrap();
        assert_eq!(sb[0].mode, "sparse+bm25");
        assert!(sb
            .iter()
            .all(|r| r.vector_rank.is_none() && r.vector_score.is_none()));
        assert!(sb
            .iter()
            .any(|r| r.sparse_rank.is_some() && r.bm25_rank.is_some()));

        // 4. vector + sparse + bm25: full LTR multi-feature payload!
        let all = query_with_retrievers(
            &minsync_dir,
            "t1 t2",
            5,
            &MockEmbedder,
            Some(&encoder),
            &store,
            None,
            Retrievers {
                vector: true,
                sparse: true,
                bm25: true,
            },
        )
        .await
        .unwrap();
        assert_eq!(all[0].mode, "vector+sparse+bm25");
        let both_hit = all
            .iter()
            .find(|r| r.doc_id == "d_both")
            .expect("d_both present");
        assert!(both_hit.vector_rank.is_some());
        assert!(both_hit.sparse_rank.is_some());
        assert!(both_hit.bm25_rank.is_some());
        assert!(both_hit.vector_score.is_some());
        assert!(both_hit.sparse_score.is_some());
        assert!(both_hit.bm25_score.is_some());
        // RRF score equals sum of 1/(60+rank) across the three channels.
        let expected_rrf = 1.0 / (60.0 + both_hit.vector_rank.unwrap() as f32)
            + 1.0 / (60.0 + both_hit.sparse_rank.unwrap() as f32)
            + 1.0 / (60.0 + both_hit.bm25_rank.unwrap() as f32);
        assert!((both_hit.score - expected_rrf).abs() < 1e-6);
    }

    fn make_hit(id: &str, chunk_type: &str, score: f32) -> QueryHit {
        QueryHit {
            doc_id: id.to_string(),
            path: if chunk_type == "image" {
                format!("{id}.png")
            } else {
                format!("{id}.md")
            },
            heading_path: String::new(),
            chunk_type: chunk_type.to_string(),
            text: if chunk_type == "image" {
                String::new()
            } else {
                format!("body of {id}")
            },
            score,
            content_hash: format!("h-{id}"),
        }
    }

    #[test]
    fn fuse_rankings_normalizes_single_channel_image_hits_in_2channel_hybrid() {
        // Rank #1 visual match vs 60 mediocre text hits present in both vector and sparse.
        let mut vector_hits = vec![make_hit("passport_img", "image", 0.92)];
        let mut sparse_hits = Vec::new();
        for i in 1..=60 {
            let id = format!("txt_{i:02}");
            vector_hits.push(make_hit(&id, "text", 0.50 - i as f32 * 0.001));
            sparse_hits.push(make_hit(&id, "text", 5.0 - i as f32 * 0.05));
        }

        let fused = fuse_rankings(Some(vector_hits), Some(sparse_hits), None, 10);
        assert_eq!(
            fused[0].hit.doc_id, "passport_img",
            "vector rank #1 image must not be starved below vector#60+sparse#60 text hits"
        );
        let expected_img = 2.0 / 61.0;
        assert!((fused[0].hit.score - expected_img).abs() < 1e-6);
        assert_eq!(fused[0].vector_rank, Some(1));
        assert_eq!(fused[0].sparse_rank, None);

        // Text chunk RRF scores remain exact unscaled sums across both channels.
        let txt1 = fused
            .iter()
            .find(|h| h.hit.doc_id == "txt_01")
            .expect("txt_01 present");
        let expected_txt1 = 1.0 / 62.0 + 1.0 / 61.0;
        assert!((txt1.hit.score - expected_txt1).abs() < 1e-6);
    }

    #[test]
    fn fuse_rankings_normalizes_single_channel_image_hits_in_3channel_hybrid() {
        let vector_hits = vec![
            make_hit("cat_img", "image", 0.91),
            make_hit("txt_a", "text", 0.80),
            make_hit("txt_b", "text", 0.70),
        ];
        let sparse_hits = vec![
            make_hit("txt_b", "text", 8.0),
            make_hit("txt_a", "text", 7.0),
        ];
        let bm25_hits = vec![
            make_hit("txt_b", "text", 6.0),
            make_hit("txt_a", "text", 5.0),
        ];

        let fused = fuse_rankings(Some(vector_hits), Some(sparse_hits), Some(bm25_hits), 5);
        let img = fused
            .iter()
            .find(|h| h.hit.doc_id == "cat_img")
            .expect("cat_img present");
        assert!((img.hit.score - 3.0 / 61.0).abs() < 1e-6);
        assert_eq!(fused[0].hit.doc_id, "cat_img");
    }

    #[test]
    fn fuse_rankings_normalizes_audio_and_video_dense_only_hits_too() {
        let vector_hits = vec![
            make_hit("clip_v", "video", 0.93),
            make_hit("clip_a", "audio", 0.91),
            make_hit("txt_0", "text", 0.82),
            make_hit("txt_1", "text", 0.80),
        ];
        let sparse_hits = vec![
            make_hit("txt_1", "text", 9.0),
            make_hit("txt_0", "text", 8.0),
        ];
        let fused = fuse_rankings(Some(vector_hits), Some(sparse_hits), None, 5);
        assert_eq!(fused[0].hit.doc_id, "clip_v");
        assert_eq!(fused[1].hit.doc_id, "clip_a");
        assert!((fused[0].hit.score - 2.0 / 61.0).abs() < 1e-6);
        assert!((fused[1].hit.score - 2.0 / 62.0).abs() < 1e-6);
    }

    #[test]
    fn fuse_rankings_does_not_boost_image_when_other_channels_return_empty() {
        let vector_hits = vec![
            make_hit("txt_1", "text", 0.95),
            make_hit("img_2", "image", 0.80),
        ];
        // Sparse returned no hits (empty vec) -> only 1 active channel contributed.
        let fused = fuse_rankings(Some(vector_hits), Some(Vec::new()), None, 5);
        assert_eq!(fused[0].hit.doc_id, "txt_1");
        assert_eq!(fused[1].hit.doc_id, "img_2");
        assert!((fused[0].hit.score - 1.0 / 61.0).abs() < 1e-6);
        assert!((fused[1].hit.score - 1.0 / 62.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn hybrid_query_ranks_vector_top_image_fairly_alongside_text_docs() {
        let dir = tempfile::tempdir().unwrap();
        write_query_state(&dir, "source-1");
        let minsync_dir = dir.path().join(".minsync");

        let mut store = InMemoryStore::new();
        // Image matches query vector [1, 0, 0, 0] ("search text") perfectly, with empty text/sparse.
        let img_doc = Document {
            id: "img_match".to_string(),
            embedding: vec![1.0, 0.0, 0.0, 0.0],
            text: String::new(),
            source_id: "source-1".to_string(),
            path: "passport.png".to_string(),
            chunk_schema_id: "image-v1".to_string(),
            chunk_type: "image".to_string(),
            heading_path: String::new(),
            content_hash: "h-img".to_string(),
            seen_token: "t".to_string(),
        };
        // Text doc matches query weakly in vector ([0.7, 0.7, 0, 0]) and matches in sparse.
        let txt_doc = Document {
            id: "txt_mid".to_string(),
            embedding: vec![0.7, 0.7, 0.0, 0.0],
            text: "search text form".to_string(),
            source_id: "source-1".to_string(),
            path: "form.md".to_string(),
            chunk_schema_id: "schema-1".to_string(),
            chunk_type: "text".to_string(),
            heading_path: String::new(),
            content_hash: "h-txt".to_string(),
            seen_token: "t".to_string(),
        };
        store.upsert(&[img_doc, txt_doc]).unwrap();
        store
            .set_sparse(
                "fake/sparse",
                &[
                    ("img_match".to_string(), SparseVector::default()),
                    ("txt_mid".to_string(), term_vector("search text").unwrap()),
                ],
            )
            .unwrap();

        let encoder = FakeSparse("fake/sparse");
        let results = query(
            &minsync_dir,
            "search text",
            5,
            &MockEmbedder,
            Some(&encoder),
            &store,
            None,
            QueryMode::Hybrid,
        )
        .await
        .unwrap();

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].doc_id, "img_match");
        assert_eq!(results[0].vector_rank, Some(1));
        assert_eq!(results[0].sparse_rank, None);
    }
}
