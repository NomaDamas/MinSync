use async_trait::async_trait;
use minsync::chunker::create_chunker;
use minsync::config::Config;
use minsync::embedder::Embedder;
use minsync::error::Result;
use minsync::sparse::{SparseEncoder, SparseVector};
use minsync::sync::MinSync;
use minsync::vectorstore::lancedb_store::{IndexingConfig, LanceDbStore};
use minsync::vectorstore::VectorStore;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

struct BenchEmbedder {
    dim: usize,
    calls: AtomicUsize,
}

impl BenchEmbedder {
    fn new(dim: usize) -> Self {
        Self {
            dim,
            calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl Embedder for BenchEmbedder {
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            let seed = text
                .bytes()
                .fold(0u64, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u64));
            let mut v = vec![0.0f32; self.dim];
            for (i, slot) in v.iter_mut().enumerate() {
                let x =
                    ((seed.wrapping_add((i as u64).wrapping_mul(2654435761)) >> 8) & 0xFFFF) as f32;
                *slot = (x / 65535.0) - 0.5;
            }
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for slot in &mut v {
                *slot /= norm;
            }
            out.push(v);
        }
        Ok(out)
    }

    fn id(&self) -> &str {
        "bench:dense-768"
    }
}

struct BenchSparse {
    model: String,
    calls: AtomicUsize,
}

impl BenchSparse {
    fn new(model: &str) -> Self {
        Self {
            model: model.to_string(),
            calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl SparseEncoder for BenchSparse {
    async fn encode(&self, texts: &[String]) -> Result<Vec<SparseVector>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            let mut indices = Vec::with_capacity(96);
            let mut values = Vec::with_capacity(96);
            let seed = text
                .bytes()
                .fold(17u64, |acc, b| acc.wrapping_mul(131).wrapping_add(b as u64));
            let base = (seed % 20000) as u32;
            for j in 0..96u32 {
                indices.push(base + j * 3);
                values.push(1.0 + (j as f32) * 0.01);
            }
            if text.contains("needle_token_alpha") {
                indices.push(29999);
                values.push(50.0);
                indices.sort_unstable();
                indices.dedup();
                values.resize(indices.len(), 1.0);
                if let Some(pos) = indices.iter().position(|&id| id == 29999) {
                    values[pos] = 50.0;
                }
            }
            out.push(SparseVector::new(indices, values)?);
        }
        Ok(out)
    }

    async fn encode_query(&self, query: &str) -> Result<SparseVector> {
        let mut out = self.encode(&[query.to_string()]).await?;
        Ok(out.pop().unwrap_or_default())
    }

    fn id(&self) -> &str {
        &self.model
    }
}

struct StoreDiskStats {
    data_bytes: u64,
    fragments: usize,
    deletions: usize,
    versions: usize,
}

fn dir_stats(store_dir: &Path) -> StoreDiskStats {
    let table_dir = store_dir.join("documents.lance");
    let mut data_bytes = 0u64;
    let mut fragments = 0usize;
    if let Ok(entries) = std::fs::read_dir(table_dir.join("data")) {
        for entry in entries.flatten() {
            if let Ok(meta) = entry.metadata() {
                if meta.is_file() {
                    data_bytes += meta.len();
                    fragments += 1;
                }
            }
        }
    }
    let deletions = std::fs::read_dir(table_dir.join("_deletions"))
        .map(|rd| rd.flatten().count())
        .unwrap_or(0);
    let versions = std::fs::read_dir(table_dir.join("_versions"))
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().extension().is_some_and(|x| x == "manifest"))
                .count()
        })
        .unwrap_or(0);
    StoreDiskStats {
        data_bytes,
        fragments,
        deletions,
        versions,
    }
}

fn write_large_corpus(root: &Path, file_count: usize, sections_per_file: usize) {
    for f in 0..file_count {
        let mut buf = String::with_capacity(sections_per_file * 1800);
        for s in 0..sections_per_file {
            buf.push_str(&format!("## File {f} Section {s}\n"));
            for line in 0..22 {
                buf.push_str(&format!(
                    "Record f{f:03}-s{s:04}-l{line:02}: regional output metric {} and budget allocation {} across sector {}\n",
                    (f * 1000 + s * 37 + line * 13) % 9973,
                    (f * 500 + s * 19 + line * 7) % 4999,
                    (f + s + line) % 17
                ));
            }
            if f == file_count / 2 && s == sections_per_file / 2 {
                buf.push_str("Special marker line: needle_token_alpha unique_anchor_98765.\n");
            }
            buf.push('\n');
        }
        std::fs::write(root.join(format!("doc-{f:03}.md")), buf).expect("write corpus file");
    }
}

#[tokio::test]
async fn measure_initial_and_incremental_sync_write_amplification() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_large_corpus(dir.path(), 12, 260);

    let sync = MinSync::new(dir.path().to_path_buf());
    sync.init(false, "bench:dense-768", "line-cdc")
        .expect("init");
    let cfg_path = dir.path().join(".minsync/config.toml");
    let mut cfg = Config::load(&cfg_path).expect("load cfg");
    cfg.sync.batch_files = 4;
    cfg.sync.checkpoint_every_files = 12;
    cfg.bm25.enabled = true;
    cfg.bm25.language = "multilingual".to_string();
    cfg.save(&cfg_path).expect("save cfg");

    let chunker = create_chunker(&cfg).expect("chunker");
    let embedder = BenchEmbedder::new(768);
    let sparse: Arc<dyn SparseEncoder> = Arc::new(BenchSparse::new("bench:splade-96"));
    let sync = sync.with_sparse_encoder(sparse);

    let store_path = dir.path().join(".minsync/store");
    let indexing = IndexingConfig {
        bm25_inverted_index: true,
        bm25_language: "multilingual".to_string(),
        ..IndexingConfig::default()
    };
    let mut store =
        LanceDbStore::open_with_indexing(&store_path, 768, indexing).expect("open store");

    let t0 = Instant::now();
    let res = sync
        .sync(chunker.as_ref(), &embedder, &mut store, true, false, false)
        .await
        .expect("initial sync");
    let initial_ms = t0.elapsed().as_millis();
    let stats_initial = dir_stats(&store_path);

    println!(
        "BENCH_INITIAL chunks={} elapsed_ms={} data_mb={:.2} fragments={} deletions={} versions={} missing_sparse={}",
        res.chunks_added,
        initial_ms,
        stats_initial.data_bytes as f64 / (1024.0 * 1024.0),
        stats_initial.fragments,
        stats_initial.deletions,
        stats_initial.versions,
        store.count_missing_sparse("bench:splade-96").unwrap()
    );

    assert_eq!(store.count_missing_sparse("bench:splade-96").unwrap(), 0);
    assert_eq!(
        stats_initial.deletions, 0,
        "initial single-pass sync with sparse must produce zero deletion files"
    );
    let qv = SparseVector::new(vec![29999], vec![1.0]).unwrap();
    let hits = store.query_sparse("bench:splade-96", &qv, None, 5).unwrap();
    assert!(
        !hits.is_empty(),
        "sparse query must find needle_token_alpha"
    );
    assert!(hits[0].text.contains("needle_token_alpha"));

    std::fs::write(
        dir.path().join("doc-000.md"),
        "## Updated Doc 0\nFresh content with updated_anchor_54321 and needle_token_alpha.\n",
    )
    .expect("edit doc-000");

    let t1 = Instant::now();
    let res_inc = sync
        .sync(chunker.as_ref(), &embedder, &mut store, false, false, false)
        .await
        .expect("incremental sync");
    let inc_ms = t1.elapsed().as_millis();
    let stats_inc = dir_stats(&store_path);

    println!(
        "BENCH_INCREMENTAL added={} deleted={} elapsed_ms={} data_mb={:.2} fragments={} deletions={} versions={}",
        res_inc.chunks_added,
        res_inc.chunks_deleted,
        inc_ms,
        stats_inc.data_bytes as f64 / (1024.0 * 1024.0),
        stats_inc.fragments,
        stats_inc.deletions,
        stats_inc.versions,
    );

    assert_eq!(store.count_missing_sparse("bench:splade-96").unwrap(), 0);
    let bm25_hits = store
        .query_bm25("updated_anchor_54321", "multilingual", None, 5)
        .unwrap();
    assert!(!bm25_hits.is_empty());
    assert_eq!(bm25_hits[0].path, "doc-000.md");
}

struct FailAfterCallsEmbedder {
    inner: BenchEmbedder,
    fail_on_call: AtomicUsize,
}

#[async_trait]
impl Embedder for FailAfterCallsEmbedder {
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let call = self.inner.calls.load(Ordering::Relaxed) + 1;
        let fail_at = self.fail_on_call.load(Ordering::Relaxed);
        if fail_at > 0 && call >= fail_at {
            return Err(minsync::error::MinSyncError::Timeout(
                "simulated mid-file interrupt".into(),
            ));
        }
        self.inner.embed(texts).await
    }

    fn id(&self) -> &str {
        self.inner.id()
    }
}

#[tokio::test]
async fn mid_file_interrupt_reuses_committed_sub_batches_on_resume() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_large_corpus(dir.path(), 1, 900);

    let sync = MinSync::new(dir.path().to_path_buf());
    sync.init(false, "bench:dense-768", "line-cdc")
        .expect("init");
    let cfg_path = dir.path().join(".minsync/config.toml");
    let cfg = Config::load(&cfg_path).expect("load cfg");

    let chunker = create_chunker(&cfg).expect("chunker");
    let sparse: Arc<dyn SparseEncoder> = Arc::new(BenchSparse::new("bench:splade-96"));
    let sync = sync.with_sparse_encoder(sparse);

    let store_path = dir.path().join(".minsync/store");
    let mut store = LanceDbStore::open_with_indexing(&store_path, 768, IndexingConfig::default())
        .expect("open store");

    let embedder = FailAfterCallsEmbedder {
        inner: BenchEmbedder::new(768),
        fail_on_call: AtomicUsize::new(2),
    };
    let err = sync
        .sync(chunker.as_ref(), &embedder, &mut store, true, false, false)
        .await
        .expect_err("first run must fail on second sub-batch");
    assert!(err.to_string().contains("simulated mid-file interrupt"));
    assert_eq!(store.doc_count(), 512);
    assert_eq!(store.count_missing_sparse("bench:splade-96").unwrap(), 0);

    embedder.fail_on_call.store(0, Ordering::Relaxed);
    let resumed = sync
        .sync(chunker.as_ref(), &embedder, &mut store, false, false, false)
        .await
        .expect("resumed sync must complete");
    assert_eq!(resumed.chunks_updated, 512);
    assert!(resumed.chunks_added > 500);
    assert_eq!(store.doc_count(), 512 + resumed.chunks_added);
    assert_eq!(store.count_missing_sparse("bench:splade-96").unwrap(), 0);
}

#[tokio::test]
async fn stage2_sparse_upgrade_from_dense_only_converges_cleanly() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_large_corpus(dir.path(), 6, 200);

    let sync = MinSync::new(dir.path().to_path_buf());
    sync.init(false, "bench:dense-768", "line-cdc")
        .expect("init");
    let cfg_path = dir.path().join(".minsync/config.toml");
    let cfg = Config::load(&cfg_path).expect("load cfg");
    let chunker = create_chunker(&cfg).expect("chunker");
    let embedder = BenchEmbedder::new(768);

    let store_path = dir.path().join(".minsync/store");
    let mut store = LanceDbStore::open_with_indexing(&store_path, 768, IndexingConfig::default())
        .expect("open store");

    sync.sync(chunker.as_ref(), &embedder, &mut store, true, false, false)
        .await
        .expect("dense-only initial sync");
    let total = store.doc_count();
    assert!(total > 1000);
    assert_eq!(
        store.count_missing_sparse("bench:splade-96").unwrap(),
        total
    );

    let sparse: Arc<dyn SparseEncoder> = Arc::new(BenchSparse::new("bench:splade-96"));
    let sync_with_sparse = sync.with_sparse_encoder(sparse);
    let res = sync_with_sparse
        .sync(chunker.as_ref(), &embedder, &mut store, false, false, false)
        .await
        .expect("stage2 sparse catch-up");
    assert_eq!(res.sparse_encoded, total);
    assert_eq!(store.count_missing_sparse("bench:splade-96").unwrap(), 0);
    let qv = SparseVector::new(vec![29999], vec![1.0]).unwrap();
    let hits = store.query_sparse("bench:splade-96", &qv, None, 5).unwrap();
    assert!(!hits.is_empty());
    assert!(hits[0].text.contains("needle_token_alpha"));
}
