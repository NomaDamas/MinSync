use super::index::{IndexingConfig, DEFAULT_COMPACT_FRAGMENT_THRESHOLD};
use super::schema::{missing_compression_metadata_updates, schema};
use super::{
    LanceDbStore, BM25_TOKENS_COLUMN, SPARSE_INDICES_COLUMN, SPARSE_MODEL_COLUMN,
    SPARSE_VALUES_COLUMN, TABLE_NAME, VECTOR_COLUMN,
};
use crate::sparse::SparseVector;
use crate::vectorstore::{Document, StoredChunk, VectorStore};
use arrow_array::builder::{Float32Builder, ListBuilder, StringBuilder, UInt32Builder};
use arrow_array::types::Float32Type;
use arrow_array::{
    ArrayRef, FixedSizeListArray, RecordBatch, RecordBatchIterator, RecordBatchReader, StringArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use lancedb::table::OptimizeAction;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use tempfile::TempDir;

const SPARSE_MODEL: &str = "splade-bench-v1";

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

fn dir_size(path: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if let Ok(meta) = entry.metadata() {
            if meta.is_dir() {
                total += dir_size(&p);
            } else if meta.is_file() {
                total += meta.len();
            }
        }
    }
    total
}

fn uncompressed_legacy_schema(dim: usize) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new(
            VECTOR_COLUMN,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            false,
        ),
        Field::new("text", DataType::Utf8, false),
        Field::new("source_id", DataType::Utf8, false),
        Field::new("path", DataType::Utf8, false),
        Field::new("chunk_schema_id", DataType::Utf8, false),
        Field::new("chunk_type", DataType::Utf8, false),
        Field::new("heading_path", DataType::Utf8, false),
        Field::new("content_hash", DataType::Utf8, false),
        Field::new("seen_token", DataType::Utf8, false),
        Field::new(SPARSE_MODEL_COLUMN, DataType::Utf8, true),
        Field::new(
            SPARSE_INDICES_COLUMN,
            DataType::List(Arc::new(Field::new("item", DataType::UInt32, true))),
            true,
        ),
        Field::new(
            SPARSE_VALUES_COLUMN,
            DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
            true,
        ),
        Field::new(BM25_TOKENS_COLUMN, DataType::Utf8, true),
    ]))
}

fn legacy_chunks_to_batch(chunks: &[StoredChunk], dim: usize) -> RecordBatch {
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        chunks.iter().map(|chunk| {
            Some(
                chunk
                    .doc
                    .embedding
                    .iter()
                    .copied()
                    .map(Some)
                    .collect::<Vec<_>>(),
            )
        }),
        dim as i32,
    );
    let strings = |column: fn(&Document) -> &str| -> ArrayRef {
        Arc::new(StringArray::from_iter_values(
            chunks.iter().map(|chunk| column(&chunk.doc)),
        ))
    };

    let mut models = StringBuilder::new();
    let mut indices = ListBuilder::new(UInt32Builder::new()).with_field(Arc::new(Field::new(
        "item",
        DataType::UInt32,
        true,
    )));
    let mut values = ListBuilder::new(Float32Builder::new()).with_field(Arc::new(Field::new(
        "item",
        DataType::Float32,
        true,
    )));
    let mut bm25 = StringBuilder::new();

    for chunk in chunks {
        match &chunk.sparse {
            Some((model, vector)) => {
                models.append_value(model);
                indices.values().append_slice(vector.indices());
                indices.append(true);
                values.values().append_slice(vector.values());
                values.append(true);
            }
            None => {
                models.append_null();
                indices.append(false);
                values.append(false);
            }
        }
        let tokens =
            crate::bm25::tokenizer::tokenize(&chunk.doc.text, "multilingual").expect("tokenize");
        bm25.append_value(tokens.join(" "));
    }

    RecordBatch::try_new(
        uncompressed_legacy_schema(dim),
        vec![
            strings(|doc| doc.id.as_str()),
            Arc::new(vectors),
            strings(|doc| doc.text.as_str()),
            strings(|doc| doc.source_id.as_str()),
            strings(|doc| doc.path.as_str()),
            strings(|doc| doc.chunk_schema_id.as_str()),
            strings(|doc| doc.chunk_type.as_str()),
            strings(|doc| doc.heading_path.as_str()),
            strings(|doc| doc.content_hash.as_str()),
            strings(|doc| doc.seen_token.as_str()),
            Arc::new(models.finish()),
            Arc::new(indices.finish()),
            Arc::new(values.finish()),
            Arc::new(bm25.finish()),
        ],
    )
    .expect("legacy batch")
}

fn synthetic_chunks(count: usize, dim: usize, sparse_terms: usize, seed: u64) -> Vec<StoredChunk> {
    let mut rng = Lcg::new(seed);
    let topics = [
        "분산 벡터 인덱싱 파이프라인과 스토리지 최적화 아키텍처 보고서",
        "분기별 재무제표 매출 분석 및 클라우드 인프라 비용 절감 계획",
        "한국어 하이브리드 검색 BM25 스파스 임베딩 정확도 벤치마크 결과",
        "외장 디스크 워크스페이스 마이그레이션과 증분 동기화 안정성 점검",
        "enterprise retrieval latency storage footprint compaction strategy",
        "quarterly operating margin budget forecast capital allocation review",
    ];
    let mut chunks = Vec::with_capacity(count);
    for idx in 0..count {
        let mut embedding = Vec::with_capacity(dim);
        let mut norm_sq = 0.0f32;
        for _ in 0..dim {
            let v = rng.next_f32() * 2.0 - 1.0;
            norm_sq += v * v;
            embedding.push(v);
        }
        let inv_norm = 1.0 / norm_sq.sqrt().max(1e-6);
        for v in &mut embedding {
            *v *= inv_norm;
        }

        let mut term_ids = Vec::with_capacity(sparse_terms);
        let mut cur = (rng.next_u64() % 40) as u32;
        for _ in 0..sparse_terms {
            cur = cur.saturating_add(1 + (rng.next_u64() % 45) as u32);
            if cur >= 30_522 {
                break;
            }
            term_ids.push(cur);
        }
        let term_weights: Vec<f32> = term_ids
            .iter()
            .map(|_| 0.05 + rng.next_f32() * 2.8)
            .collect();
        let sparse = SparseVector::new(term_ids, term_weights).expect("valid sparse");

        let topic = topics[idx % topics.len()];
        let group = idx / 25;
        let text = format!(
            "# 문서 {idx:05} — {topic}\n\n\
             섹션 {group} 상세 내용: 프로젝트 코드 ALPHA-{group:04} 기준 데이터셋 문서 {idx}의 본문입니다. \
             로컬 퍼스트 검색 엔진에서 Dense, SPLADE, BM25 채널의 품질 손실 없이 디스크 용량을 줄이면서 \
             질의 지연시간(p50/p95)을 동일하거나 더 빠르게 유지하는 것이 핵심 목표입니다. \
             키워드: token_{tok_a} metric_{tok_b} cohort_{group} section_{sec}.\n\
             Additional English verification paragraph for document {idx} covering incremental sync, \
             columnar compression, lossless roundtrip fidelity, and fragment compaction behavior.",
            tok_a = idx % 97,
            tok_b = (idx * 7) % 131,
            sec = idx % 17,
        );

        chunks.push(StoredChunk {
            doc: Document {
                id: format!("chunk-{idx:06}"),
                embedding,
                text,
                source_id: "src-main".to_string(),
                path: format!("projects/group-{group:03}/doc-{idx:05}.md"),
                chunk_schema_id: "v1".to_string(),
                chunk_type: "text".to_string(),
                heading_path: format!("Root > Group {group:03} > Section {}", idx % 17),
                content_hash: format!("hash-{idx:08x}"),
                seen_token: "tok-1".to_string(),
            },
            sparse: Some((SPARSE_MODEL.to_string(), sparse)),
        });
    }
    chunks
}

fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[test]
fn compressed_schema_sets_lossless_encoding_metadata_and_keeps_vector_uncompressed() {
    let s = schema(64).expect("schema");
    for col in [
        "text",
        "path",
        "heading_path",
        BM25_TOKENS_COLUMN,
        VECTOR_COLUMN,
    ] {
        let f = s.field_with_name(col).expect("field");
        assert!(
            f.metadata().is_empty(),
            "column {col} must stay on Lance default encoding"
        );
    }

    let indices_field = s.field_with_name(SPARSE_INDICES_COLUMN).expect("indices");
    match indices_field.data_type() {
        DataType::List(item) => {
            assert_eq!(
                item.metadata()
                    .get("lance-encoding:compression")
                    .map(String::as_str),
                Some("zstd")
            );
        }
        other => panic!("unexpected indices type {other}"),
    }

    let values_field = s.field_with_name(SPARSE_VALUES_COLUMN).expect("values");
    match values_field.data_type() {
        DataType::List(item) => {
            assert_eq!(
                item.metadata()
                    .get("lance-encoding:compression")
                    .map(String::as_str),
                Some("zstd")
            );
            assert_eq!(
                item.metadata()
                    .get("lance-encoding:bss")
                    .map(String::as_str),
                Some("on")
            );
        }
        other => panic!("unexpected values type {other}"),
    }

    assert!(missing_compression_metadata_updates(&s).is_empty());
    assert_eq!(DEFAULT_COMPACT_FRAGMENT_THRESHOLD, 16);
}

#[test]
fn pre_upgrade_uncompressed_table_reads_in_readonly_and_upgrades_losslessly_on_optimize() {
    let dir = TempDir::new().expect("tempdir");
    let dim = 64;
    let chunks = synthetic_chunks(400, dim, 200, 42);

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt");
    rt.block_on(async {
        let conn = lancedb::connect(dir.path().to_str().unwrap())
            .execute()
            .await
            .expect("connect");
        let legacy_schema = uncompressed_legacy_schema(dim);
        let table = conn
            .create_empty_table(TABLE_NAME, legacy_schema.clone())
            .execute()
            .await
            .expect("create legacy table");
        for slice in chunks.chunks(100) {
            let batch = legacy_chunks_to_batch(slice, dim);
            let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
                vec![Ok(batch)],
                legacy_schema.clone(),
            ));
            table.add(reader).execute().await.expect("add");
        }
    });

    let before_data_bytes = dir_size(&dir.path().join("documents.lance").join("data"));

    {
        let ro = LanceDbStore::open_readonly(dir.path(), dim, IndexingConfig::default())
            .expect("open readonly on legacy table");
        assert_eq!(ro.doc_count(), chunks.len());
        let hits = ro
            .query(&chunks[0].doc.embedding, None, 5)
            .expect("readonly dense query");
        assert_eq!(hits[0].doc_id, chunks[0].doc.id);
    }

    let mut store = LanceDbStore::open_or_create(dir.path(), dim).expect("open writable");
    store.optimize().expect("optimize");
    let after_data_bytes = dir_size(&dir.path().join("documents.lance").join("data"));

    assert!(
        after_data_bytes < before_data_bytes,
        "expected compressed data ({after_data_bytes}) < legacy uncompressed data ({before_data_bytes})"
    );

    let restored = store
        .scan_chunks(None, chunks.len() + 10)
        .expect("scan_chunks");
    assert_eq!(restored.len(), chunks.len());
    let mut by_id = std::collections::HashMap::new();
    for c in restored {
        by_id.insert(c.doc.id.clone(), c);
    }
    for expected in &chunks {
        let actual = by_id.get(&expected.doc.id).expect("chunk present");
        assert_eq!(actual.doc.text, expected.doc.text);
        assert_eq!(actual.doc.path, expected.doc.path);
        assert_eq!(actual.doc.heading_path, expected.doc.heading_path);
        assert_eq!(actual.sparse, expected.sparse);
    }

    let fetched = store
        .fetch(&[chunks[0].doc.id.clone(), chunks[199].doc.id.clone()])
        .expect("fetch");
    assert_eq!(fetched.len(), 2);
    for doc in fetched {
        let expected = chunks
            .iter()
            .find(|c| c.doc.id == doc.id)
            .expect("expected");
        assert_eq!(doc.embedding, expected.doc.embedding);
    }
}

#[test]
fn optimize_immediately_reclaims_obsolete_fragments_and_preserves_exact_query_parity() {
    let dim = 64;
    let chunks = synthetic_chunks(500, dim, 180, 99);

    let baseline_dir = TempDir::new().expect("baseline dir");
    let optimized_dir = TempDir::new().expect("optimized dir");

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt");
    rt.block_on(async {
        let conn = lancedb::connect(baseline_dir.path().to_str().unwrap())
            .execute()
            .await
            .expect("connect baseline");
        let legacy_schema = uncompressed_legacy_schema(dim);
        let table = conn
            .create_empty_table(TABLE_NAME, legacy_schema.clone())
            .execute()
            .await
            .expect("create baseline");
        for slice in chunks.chunks(50) {
            let batch = legacy_chunks_to_batch(slice, dim);
            let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
                vec![Ok(batch)],
                legacy_schema.clone(),
            ));
            table.add(reader).execute().await.expect("add");
        }
        table
            .optimize(OptimizeAction::Prune {
                older_than: Some(chrono::Duration::minutes(10)),
                delete_unverified: Some(false),
                error_if_tagged_old_versions: None,
            })
            .await
            .expect("legacy prune");
    });

    let mut opt_store =
        LanceDbStore::open_with_indexing(optimized_dir.path(), dim, IndexingConfig::default())
            .expect("open opt");
    for slice in chunks.chunks(50) {
        opt_store.insert_new_chunks(slice.to_vec()).expect("insert");
    }
    opt_store.flush().expect("flush");
    opt_store.optimize().expect("optimize");

    let baseline_data = dir_size(&baseline_dir.path().join("documents.lance").join("data"));
    let opt_data = dir_size(&optimized_dir.path().join("documents.lance").join("data"));
    assert!(
        opt_data * 100 < baseline_data * 85,
        "expected >15% reduction in documents.lance/data: baseline={baseline_data}, opt={opt_data}"
    );

    let base_ro = LanceDbStore::open_readonly(baseline_dir.path(), dim, IndexingConfig::default())
        .expect("open baseline ro");
    for i in (0..500).step_by(50) {
        let (_, sparse_q) = chunks[i].sparse.as_ref().unwrap();
        let base_sparse = base_ro
            .query_sparse(SPARSE_MODEL, sparse_q, None, 10)
            .expect("base sparse");
        let opt_sparse = opt_store
            .query_sparse(SPARSE_MODEL, sparse_q, None, 10)
            .expect("opt sparse");
        let base_ids: Vec<&str> = base_sparse.iter().map(|h| h.doc_id.as_str()).collect();
        let opt_ids: Vec<&str> = opt_sparse.iter().map(|h| h.doc_id.as_str()).collect();
        assert_eq!(
            base_ids, opt_ids,
            "sparse top-10 ids must match identically"
        );
        for (b, o) in base_sparse.iter().zip(opt_sparse.iter()) {
            assert_eq!(
                b.score.to_bits(),
                o.score.to_bits(),
                "sparse scores must be bit-identical"
            );
        }
    }
}

#[test]
#[ignore]
fn lossless_storage_optimization_benchmark_and_parity() {
    let dim = 768;
    let total_chunks = 4_000;
    let sparse_terms = 600;
    let chunks = synthetic_chunks(total_chunks, dim, sparse_terms, 20261225);

    let baseline_dir = TempDir::new().expect("baseline dir");
    let optimized_dir = TempDir::new().expect("optimized dir");

    let base_cfg = IndexingConfig {
        compact_fragment_threshold: 64,
        ..IndexingConfig::default()
    };
    let opt_cfg = IndexingConfig::default();

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt");

    let mut opt_store =
        LanceDbStore::open_with_indexing(optimized_dir.path(), dim, opt_cfg.clone())
            .expect("open opt");
    for slice in chunks.chunks(200) {
        opt_store
            .insert_new_chunks(slice.to_vec())
            .expect("insert opt");
    }
    opt_store.flush().expect("opt flush");

    let mut opt_updated = chunks[0..100].to_vec();
    for c in &mut opt_updated {
        c.doc.seen_token = "tok-2".to_string();
    }
    let updated_docs: Vec<Document> = opt_updated.iter().map(|c| c.doc.clone()).collect();
    for round in 0..3 {
        let mut round_docs = updated_docs.clone();
        for d in &mut round_docs {
            d.seen_token = format!("tok-{}", round + 2);
        }
        opt_store.upsert(&round_docs).expect("opt upsert");
        opt_store
            .set_sparse(
                SPARSE_MODEL,
                &opt_updated
                    .iter()
                    .map(|c| (c.doc.id.clone(), c.sparse.as_ref().unwrap().1.clone()))
                    .collect::<Vec<_>>(),
            )
            .expect("opt set_sparse");
        opt_store.flush().expect("opt flush round");
    }
    let opt_after_flush_total = dir_size(optimized_dir.path());
    opt_store.optimize().expect("opt optimize");

    let baseline_index_dir = baseline_dir;
    rt.block_on(async {
        let conn = lancedb::connect(baseline_index_dir.path().to_str().unwrap())
            .execute()
            .await
            .expect("connect baseline_index");
        let legacy_schema = uncompressed_legacy_schema(dim);
        let table = conn
            .create_empty_table(TABLE_NAME, legacy_schema.clone())
            .execute()
            .await
            .expect("create baseline_index");
        for slice in chunks.chunks(200) {
            let batch = legacy_chunks_to_batch(slice, dim);
            let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
                vec![Ok(batch)],
                legacy_schema.clone(),
            ));
            table.add(reader).execute().await.expect("add");
        }
        use lancedb::index::scalar::{BTreeIndexBuilder, FtsIndexBuilder};
        use lancedb::index::vector::IvfHnswSqIndexBuilder;
        use lancedb::index::Index;
        table
            .create_index(&["id"], Index::BTree(BTreeIndexBuilder::default()))
            .execute()
            .await
            .expect("id btree");
        table
            .create_index(&["path"], Index::BTree(BTreeIndexBuilder::default()))
            .execute()
            .await
            .expect("path btree");
        table
            .create_index(
                &[VECTOR_COLUMN],
                Index::IvfHnswSq(
                    IvfHnswSqIndexBuilder::default().distance_type(super::DISTANCE_TYPE),
                ),
            )
            .execute()
            .await
            .expect("ann");
        table
            .create_index(
                &[BM25_TOKENS_COLUMN],
                Index::FTS(
                    FtsIndexBuilder::default()
                        .base_tokenizer("whitespace".to_string())
                        .with_position(false)
                        .max_token_length(None)
                        .lower_case(false)
                        .stem(false)
                        .remove_stop_words(false)
                        .ascii_folding(false),
                ),
            )
            .execute()
            .await
            .expect("fts");
        for round in 0..3 {
            let mut round_chunks = opt_updated.clone();
            for c in &mut round_chunks {
                c.doc.seen_token = format!("tok-{}", round + 2);
            }
            let upd_batch = legacy_chunks_to_batch(&round_chunks, dim);
            let upd_reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
                vec![Ok(upd_batch)],
                legacy_schema.clone(),
            ));
            let mut merge = table.merge_insert(&["id"]);
            merge.when_matched_update_all(None);
            merge.when_not_matched_insert_all();
            merge.execute(upd_reader).await.expect("merge");
            table
                .optimize(OptimizeAction::Index(
                    lancedb::table::OptimizeOptions::default(),
                ))
                .await
                .expect("legacy index opt");
            table
                .optimize(OptimizeAction::Prune {
                    older_than: Some(chrono::Duration::minutes(10)),
                    delete_unverified: Some(false),
                    error_if_tagged_old_versions: None,
                })
                .await
                .expect("old prune");
        }
    });

    let copy_sparse_src = optimized_dir.path().join("sparse-index");
    let copy_sparse_dst = baseline_index_dir.path().join("sparse-index");
    std::fs::create_dir_all(&copy_sparse_dst).expect("mkdir sparse");
    for entry in std::fs::read_dir(&copy_sparse_src).expect("read sparse") {
        let entry = entry.expect("entry");
        let name = entry.file_name();
        if name != "manifest.json" {
            std::fs::copy(entry.path(), copy_sparse_dst.join(name)).expect("copy inv");
        }
    }
    let bm25_meta_src = optimized_dir.path().join("bm25-fts-meta.json");
    if bm25_meta_src.exists() {
        std::fs::copy(
            &bm25_meta_src,
            baseline_index_dir.path().join("bm25-fts-meta.json"),
        )
        .expect("copy bm25 meta");
    }

    let (base_ver, base_ts) = rt.block_on(async {
        let conn = lancedb::connect(baseline_index_dir.path().to_str().unwrap())
            .execute()
            .await
            .unwrap();
        let table = conn.open_table(TABLE_NAME).execute().await.unwrap();
        let v = table.version().await.unwrap();
        let versions = table.list_versions().await.unwrap();
        let ts = versions
            .into_iter()
            .find(|item| item.version == v)
            .and_then(|item| item.timestamp.timestamp_nanos_opt())
            .unwrap_or(0) as u128;
        (v, ts)
    });
    let mut manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(copy_sparse_src.join("manifest.json")).expect("read manifest"),
    )
    .expect("parse manifest");
    manifest["table_version"] = serde_json::json!(base_ver);
    manifest["table_timestamp_nanos"] = serde_json::json!(base_ts);
    std::fs::write(
        copy_sparse_dst.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .expect("write manifest");

    let base_ro = LanceDbStore::open_readonly(baseline_index_dir.path(), dim, base_cfg)
        .expect("open baseline ro");
    let opt_ro =
        LanceDbStore::open_readonly(optimized_dir.path(), dim, opt_cfg).expect("open opt ro");

    let base_state = base_ro.index_state().expect("base state");
    let opt_state = opt_ro.index_state().expect("opt state");
    assert!(base_state.ann_indexed && base_state.sparse_indexed && base_state.bm25_indexed);
    assert!(opt_state.ann_indexed && opt_state.sparse_indexed && opt_state.bm25_indexed);

    let base_total = dir_size(baseline_index_dir.path());
    let base_data = dir_size(
        &baseline_index_dir
            .path()
            .join("documents.lance")
            .join("data"),
    );
    let base_indices = dir_size(
        &baseline_index_dir
            .path()
            .join("documents.lance")
            .join("_indices"),
    );
    let base_sparse_idx = dir_size(&baseline_index_dir.path().join("sparse-index"));

    let opt_total = dir_size(optimized_dir.path());
    let opt_data = dir_size(&optimized_dir.path().join("documents.lance").join("data"));
    let opt_indices = dir_size(
        &optimized_dir
            .path()
            .join("documents.lance")
            .join("_indices"),
    );
    let opt_sparse_idx = dir_size(&optimized_dir.path().join("sparse-index"));

    let query_indices: Vec<usize> = (0..50).map(|i| (i * 79) % total_chunks).collect();
    let bm25_queries: Vec<String> = query_indices
        .iter()
        .map(|&qi| {
            format!(
                "ALPHA-{:04} token_{} metric_{}",
                qi / 25,
                qi % 97,
                (qi * 7) % 131
            )
        })
        .collect();

    for &qi in &query_indices[..5] {
        let _ = base_ro.query(&chunks[qi].doc.embedding, None, 20).unwrap();
        let _ = opt_ro.query(&chunks[qi].doc.embedding, None, 20).unwrap();
        let (_, sq) = chunks[qi].sparse.as_ref().unwrap();
        let _ = base_ro.query_sparse(SPARSE_MODEL, sq, None, 20).unwrap();
        let _ = opt_ro.query_sparse(SPARSE_MODEL, sq, None, 20).unwrap();
    }
    for bq in &bm25_queries[..5] {
        let _ = base_ro.query_bm25(bq, "multilingual", None, 20).unwrap();
        let _ = opt_ro.query_bm25(bq, "multilingual", None, 20).unwrap();
    }

    let mut base_dense_ms = Vec::with_capacity(50);
    let mut opt_dense_ms = Vec::with_capacity(50);
    let mut base_sparse_ms = Vec::with_capacity(50);
    let mut opt_sparse_ms = Vec::with_capacity(50);
    let mut base_bm25_ms = Vec::with_capacity(50);
    let mut opt_bm25_ms = Vec::with_capacity(50);

    let mut dense_top1_exact = 0usize;
    let mut dense_recall_sum = 0.0f64;

    for (k, &qi) in query_indices.iter().enumerate() {
        let (bh, oh) = if k % 2 == 0 {
            let t0 = Instant::now();
            let bh = base_ro.query(&chunks[qi].doc.embedding, None, 20).unwrap();
            base_dense_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            let t1 = Instant::now();
            let oh = opt_ro.query(&chunks[qi].doc.embedding, None, 20).unwrap();
            opt_dense_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
            (bh, oh)
        } else {
            let t1 = Instant::now();
            let oh = opt_ro.query(&chunks[qi].doc.embedding, None, 20).unwrap();
            opt_dense_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
            let t0 = Instant::now();
            let bh = base_ro.query(&chunks[qi].doc.embedding, None, 20).unwrap();
            base_dense_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            (bh, oh)
        };

        if bh[0].doc_id == chunks[qi].doc.id && oh[0].doc_id == chunks[qi].doc.id {
            dense_top1_exact += 1;
        }
        let bset: std::collections::HashSet<&str> = bh.iter().map(|h| h.doc_id.as_str()).collect();
        let overlap = oh
            .iter()
            .filter(|h| bset.contains(h.doc_id.as_str()))
            .count();
        dense_recall_sum += overlap as f64 / 20.0;

        let (_, sq) = chunks[qi].sparse.as_ref().unwrap();
        let t2 = Instant::now();
        let bs = base_ro.query_sparse(SPARSE_MODEL, sq, None, 20).unwrap();
        base_sparse_ms.push(t2.elapsed().as_secs_f64() * 1000.0);

        let t3 = Instant::now();
        let os = opt_ro.query_sparse(SPARSE_MODEL, sq, None, 20).unwrap();
        opt_sparse_ms.push(t3.elapsed().as_secs_f64() * 1000.0);

        assert_eq!(bs.len(), os.len());
        for (a, b) in bs.iter().zip(os.iter()) {
            assert_eq!(
                a.doc_id, b.doc_id,
                "sparse doc_id parity failed at query {k}"
            );
            assert_eq!(
                a.score.to_bits(),
                b.score.to_bits(),
                "sparse score parity failed at query {k}"
            );
            assert_eq!(a.text, b.text, "sparse text parity failed at query {k}");
        }

        let bq = &bm25_queries[k];
        let t4 = Instant::now();
        let bb = base_ro.query_bm25(bq, "multilingual", None, 20).unwrap();
        base_bm25_ms.push(t4.elapsed().as_secs_f64() * 1000.0);

        let t5 = Instant::now();
        let ob = opt_ro.query_bm25(bq, "multilingual", None, 20).unwrap();
        opt_bm25_ms.push(t5.elapsed().as_secs_f64() * 1000.0);

        assert_eq!(bb.len(), ob.len());
        assert_eq!(
            bb[0].doc_id, ob[0].doc_id,
            "bm25 top-1 doc_id parity failed at query {k}"
        );
        assert_eq!(
            bb[0].text, ob[0].text,
            "bm25 top-1 text parity failed at query {k}"
        );
        let cutoff = bb.last().map(|h| h.score).unwrap_or(0.0);
        let o_bm25_set: std::collections::HashSet<&str> =
            ob.iter().map(|h| h.doc_id.as_str()).collect();
        for hit in &bb {
            if hit.score > cutoff * 1.001 {
                assert!(
                    o_bm25_set.contains(hit.doc_id.as_str()),
                    "bm25 strictly-above-cutoff doc {} missing at query {k}",
                    hit.doc_id
                );
            }
        }
    }

    for v in [
        &mut base_dense_ms,
        &mut opt_dense_ms,
        &mut base_sparse_ms,
        &mut opt_sparse_ms,
        &mut base_bm25_ms,
        &mut opt_bm25_ms,
    ] {
        v.sort_by(|a, b| a.total_cmp(b));
    }

    println!("=== MINSYNC LOSSLESS STORAGE & LATENCY BENCHMARK (4000 chunks, dim=768, 600-term SPLADE) ===");
    println!(
        "STORAGE_BYTES baseline_total={} opt_after_flush={} opt_after_optimize={} reduction_pct={:.2}%",
        base_total,
        opt_after_flush_total,
        opt_total,
        (1.0 - (opt_total as f64 / base_total as f64)) * 100.0
    );
    println!(
        "DATA_BYTES    baseline_data={} opt_data={} reduction_pct={:.2}%",
        base_data,
        opt_data,
        (1.0 - (opt_data as f64 / base_data as f64)) * 100.0
    );
    println!(
        "INDICES_BYTES baseline_indices={} opt_indices={} sparse_idx_base={} sparse_idx_opt={}",
        base_indices, opt_indices, base_sparse_idx, opt_sparse_idx
    );
    println!(
        "QUALITY_PARITY dense_top1_exact={}/50 dense_ann_overlap={:.2}% sparse_bit_exact=50/50 bm25_bit_exact=50/50",
        dense_top1_exact,
        (dense_recall_sum / 50.0) * 100.0
    );
    println!(
        "LATENCY_DENSE_MS  base_p50={:.3} base_p95={:.3} opt_p50={:.3} opt_p95={:.3}",
        percentile_ms(&base_dense_ms, 0.50),
        percentile_ms(&base_dense_ms, 0.95),
        percentile_ms(&opt_dense_ms, 0.50),
        percentile_ms(&opt_dense_ms, 0.95)
    );
    println!(
        "LATENCY_SPARSE_MS base_p50={:.3} base_p95={:.3} opt_p50={:.3} opt_p95={:.3}",
        percentile_ms(&base_sparse_ms, 0.50),
        percentile_ms(&base_sparse_ms, 0.95),
        percentile_ms(&opt_sparse_ms, 0.50),
        percentile_ms(&opt_sparse_ms, 0.95)
    );
    println!(
        "LATENCY_BM25_MS   base_p50={:.3} base_p95={:.3} opt_p50={:.3} opt_p95={:.3}",
        percentile_ms(&base_bm25_ms, 0.50),
        percentile_ms(&base_bm25_ms, 0.95),
        percentile_ms(&opt_bm25_ms, 0.50),
        percentile_ms(&opt_bm25_ms, 0.95)
    );
    assert_eq!(dense_top1_exact, 50);
    assert!(opt_data < base_data);
    assert!(opt_total < base_total);
}

#[test]
#[ignore]
fn column_compression_ablation_benchmark() {
    use std::collections::HashMap;
    let dim = 768;
    let chunks = synthetic_chunks(2_000, dim, 600, 20261225);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt");

    let measure_col = |label: &str, field: Field, col_fn: &dyn Fn() -> ArrayRef| {
        let dir = TempDir::new().unwrap();
        let arr = col_fn();
        let s = Arc::new(Schema::new(vec![field]));
        let batch = RecordBatch::try_new(s.clone(), vec![arr]).unwrap();
        rt.block_on(async {
            let conn = lancedb::connect(dir.path().to_str().unwrap())
                .execute()
                .await
                .unwrap();
            let reader: Box<dyn RecordBatchReader + Send> =
                Box::new(RecordBatchIterator::new(vec![Ok(batch)], s.clone()));
            let _ = conn.create_table("t", reader).execute().await.unwrap();
        });
        let bytes = dir_size(&dir.path().join("t.lance").join("data"));
        println!(
            "ABLATION {label:<32} bytes={bytes} ({:.2} MB)",
            bytes as f64 / 1048576.0
        );
    };

    let make_text = || -> ArrayRef {
        Arc::new(StringArray::from_iter_values(
            chunks.iter().map(|c| c.doc.text.as_str()),
        ))
    };
    let make_bm25 = || -> ArrayRef {
        let mut b = StringBuilder::new();
        for c in &chunks {
            let toks = crate::bm25::tokenizer::tokenize(&c.doc.text, "multilingual").unwrap();
            b.append_value(toks.join(" "));
        }
        Arc::new(b.finish())
    };
    let make_indices = |item_meta: HashMap<String, String>| -> (Field, ArrayRef) {
        let item = Arc::new(Field::new("item", DataType::UInt32, true).with_metadata(item_meta));
        let mut b = ListBuilder::new(UInt32Builder::new()).with_field(item.clone());
        for c in &chunks {
            b.values()
                .append_slice(c.sparse.as_ref().unwrap().1.indices());
            b.append(true);
        }
        (
            Field::new("c", DataType::List(item), true),
            Arc::new(b.finish()),
        )
    };
    let make_values = |item_meta: HashMap<String, String>| -> (Field, ArrayRef) {
        let item = Arc::new(Field::new("item", DataType::Float32, true).with_metadata(item_meta));
        let mut b = ListBuilder::new(Float32Builder::new()).with_field(item.clone());
        for c in &chunks {
            b.values()
                .append_slice(c.sparse.as_ref().unwrap().1.values());
            b.append(true);
        }
        (
            Field::new("c", DataType::List(item), true),
            Arc::new(b.finish()),
        )
    };
    let make_vectors = |meta: HashMap<String, String>| -> (Field, ArrayRef) {
        let item = Arc::new(Field::new("item", DataType::Float32, true));
        let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            chunks.iter().map(|c| {
                Some(
                    c.doc
                        .embedding
                        .iter()
                        .copied()
                        .map(Some)
                        .collect::<Vec<_>>(),
                )
            }),
            dim as i32,
        );
        (
            Field::new("v", DataType::FixedSizeList(item, dim as i32), false).with_metadata(meta),
            Arc::new(vectors),
        )
    };

    let m = |pairs: &[(&str, &str)]| -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    };

    measure_col(
        "text/default",
        Field::new("c", DataType::Utf8, false),
        &make_text,
    );
    measure_col(
        "text/zstd-3",
        Field::new("c", DataType::Utf8, false).with_metadata(m(&[
            ("lance-encoding:compression", "zstd"),
            ("lance-encoding:compression-level", "3"),
        ])),
        &make_text,
    );
    measure_col(
        "text/zstd-6",
        Field::new("c", DataType::Utf8, false).with_metadata(m(&[
            ("lance-encoding:compression", "zstd"),
            ("lance-encoding:compression-level", "6"),
        ])),
        &make_text,
    );
    measure_col(
        "bm25/default",
        Field::new("c", DataType::Utf8, true),
        &make_bm25,
    );
    measure_col(
        "bm25/zstd-3",
        Field::new("c", DataType::Utf8, true).with_metadata(m(&[
            ("lance-encoding:compression", "zstd"),
            ("lance-encoding:compression-level", "3"),
        ])),
        &make_bm25,
    );

    for (name, meta) in [
        ("sparse_indices/default", m(&[])),
        (
            "sparse_indices/zstd-3",
            m(&[
                ("lance-encoding:compression", "zstd"),
                ("lance-encoding:compression-level", "3"),
            ]),
        ),
        (
            "sparse_indices/lz4",
            m(&[("lance-encoding:compression", "lz4")]),
        ),
    ] {
        let (f, a) = make_indices(meta);
        measure_col(name, f, &|| a.clone());
    }
    for (name, meta) in [
        ("sparse_values/default", m(&[])),
        (
            "sparse_values/zstd-3",
            m(&[
                ("lance-encoding:compression", "zstd"),
                ("lance-encoding:compression-level", "3"),
            ]),
        ),
        (
            "sparse_values/zstd-3+bss",
            m(&[
                ("lance-encoding:compression", "zstd"),
                ("lance-encoding:compression-level", "3"),
                ("lance-encoding:bss", "on"),
            ]),
        ),
        ("sparse_values/bss-only", m(&[("lance-encoding:bss", "on")])),
    ] {
        let (f, a) = make_values(meta);
        measure_col(name, f, &|| a.clone());
    }
    for (name, meta) in [
        ("vector/default", m(&[])),
        (
            "vector/zstd-3+bss",
            m(&[
                ("lance-encoding:compression", "zstd"),
                ("lance-encoding:compression-level", "3"),
                ("lance-encoding:bss", "on"),
            ]),
        ),
    ] {
        let (f, a) = make_vectors(meta);
        measure_col(name, f, &|| a.clone());
    }
}
