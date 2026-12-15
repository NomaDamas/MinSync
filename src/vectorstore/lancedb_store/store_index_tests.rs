use super::*;
use crate::sparse::SparseVector;
use tempfile::TempDir;

fn doc(id: &str, path: &str) -> Document {
    Document {
        id: id.to_string(),
        embedding: vec![1.0, 0.0, 0.0, 0.0],
        text: format!("text {id}"),
        source_id: "source-1".to_string(),
        path: path.to_string(),
        chunk_schema_id: "schema-1".to_string(),
        chunk_type: "text".to_string(),
        heading_path: String::new(),
        content_hash: format!("hash-{id}"),
        seen_token: "t".to_string(),
    }
}

fn sv(pairs: &[(u32, f32)]) -> SparseVector {
    SparseVector::from_pairs(pairs.iter().copied())
}

fn indexed_store() -> (TempDir, LanceDbStore) {
    let dir = tempfile::tempdir().expect("create tempdir");
    let store = LanceDbStore::open_with_indexing(
        dir.path(),
        4,
        IndexingConfig {
            sparse_index_min_rows: 1,
            sparse_index_memory_postings: 16,
            ..IndexingConfig::default()
        },
    )
    .expect("create store");
    (dir, store)
}

fn plain_scan_store(dir: &std::path::Path) -> LanceDbStore {
    LanceDbStore::open_with_indexing(
        dir,
        4,
        IndexingConfig {
            sparse_inverted_index: false,
            ..IndexingConfig::default()
        },
    )
    .expect("open store without the index")
}

fn ranked(hits: &[crate::vectorstore::QueryHit]) -> Vec<(String, f32)> {
    hits.iter()
        .map(|hit| (hit.doc_id.clone(), hit.score))
        .collect()
}

fn seed(store: &mut LanceDbStore, n: usize) -> Vec<(String, SparseVector)> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state >> 33
    };
    let docs: Vec<_> = (0..n)
        .map(|i| doc(&format!("d{i:05}"), &format!("f{}.txt", i % 7)))
        .collect();
    store.upsert(&docs).expect("seed rows");
    let rows: Vec<(String, SparseVector)> = docs
        .iter()
        .map(|doc| {
            let terms = next() % 9;
            let vector = sv(&(0..terms)
                .map(|_| ((next() % 40) as u32, (next() % 500 + 1) as f32 / 50.0))
                .collect::<Vec<_>>());
            (doc.id.clone(), vector)
        })
        .collect();
    store.set_sparse("m", &rows).expect("set sparse");
    rows
}

#[test]
fn an_indexed_query_returns_exactly_what_the_scan_returns() {
    let (dir, mut store) = indexed_store();
    seed(&mut store, 400);
    store.flush().expect("flush builds the index");
    assert!(
        store.sparse_index_ready().expect("state"),
        "flush must leave an index for a table above the minimum"
    );

    let scan = plain_scan_store(dir.path());
    for query in [
        sv(&[(1, 1.0)]),
        sv(&[(3, 0.5), (9, 2.0), (30, 1.0)]),
        sv(&[(39, 1.0), (2, 1.0), (7, 1.0), (12, 1.0)]),
    ] {
        for k in [1, 5, 50, 1000] {
            let via_index = store.query_sparse("m", &query, None, k).expect("indexed");
            let via_scan = scan.query_sparse("m", &query, None, k).expect("scan");
            assert_eq!(ranked(&via_index), ranked(&via_scan), "k {k} {query:?}");
            let paths: Vec<_> = via_index.iter().map(|h| h.path.clone()).collect();
            let want: Vec<_> = via_scan.iter().map(|h| h.path.clone()).collect();
            assert_eq!(paths, want, "metadata comes from the table either way");
        }
    }
}

#[test]
fn a_retry_removes_interrupted_index_builds_without_touching_other_files() {
    let (dir, mut store) = indexed_store();
    seed(&mut store, 40);
    let orphan = dir.path().join(".minsync-sparse-index-interrupted");
    let unrelated = dir.path().join("other.tmp");
    std::fs::write(&orphan, b"partial index").unwrap();
    std::fs::write(&unrelated, b"unrelated").unwrap();
    store.flush().unwrap();
    assert!(!orphan.exists());
    assert_eq!(std::fs::read(&unrelated).unwrap(), b"unrelated");
    assert!(store.sparse_index_ready().unwrap());
}

#[test]
fn rows_tied_at_the_kth_score_are_ordered_by_id() {
    let (dir, mut store) = indexed_store();
    let docs: Vec<_> = (0..240)
        .map(|i| doc(&format!("d{i:05}"), &format!("f{}.txt", i % 5)))
        .collect();
    store.upsert(&docs).expect("rows");
    let rows: Vec<(String, SparseVector)> = docs
        .iter()
        .enumerate()
        .map(|(i, doc)| {
            let vector = if i % 4 == 0 {
                sv(&[(1, 2.0), (2, 1.0)])
            } else {
                sv(&[(1, 0.5), (3, 1.0 + (i % 11) as f32)])
            };
            (doc.id.clone(), vector)
        })
        .collect();
    store.set_sparse("m", &rows).expect("sparse");
    store.flush().expect("flush builds the index");
    assert!(store.sparse_index_ready().expect("state"));

    let scan = plain_scan_store(dir.path());
    let query = sv(&[(1, 1.0), (2, 1.0)]);
    for k in [1usize, 7, 30, 59, 60, 61, 100, 500] {
        let via_index = store.query_sparse("m", &query, None, k).expect("indexed");
        let via_scan = scan.query_sparse("m", &query, None, k).expect("scan");
        assert_eq!(ranked(&via_index), ranked(&via_scan), "k {k}");
    }
    let top = store.query_sparse("m", &query, None, 3).expect("top");
    let ids: Vec<_> = top.iter().map(|hit| hit.doc_id.as_str()).collect();
    assert_eq!(
        ids,
        ["d00000", "d00004", "d00008"],
        "ties go to the smaller id"
    );
}

#[test]
fn a_k_as_large_as_the_table_is_answered_by_the_scan_with_the_same_ranking() {
    let (dir, mut store) = indexed_store();
    seed(&mut store, 300);
    store.flush().expect("flush");
    let scan = plain_scan_store(dir.path());
    let query = sv(&[(3, 0.5), (9, 2.0), (30, 1.0), (12, 1.0)]);

    for k in [150usize, 300, 5000] {
        let via_index = store.query_sparse("m", &query, None, k).expect("indexed");
        let via_scan = scan.query_sparse("m", &query, None, k).expect("scan");
        assert_eq!(ranked(&via_index), ranked(&via_scan), "k {k}");
    }
}

#[test]
fn a_filter_is_applied_exactly_whether_or_not_an_index_exists() {
    let (dir, mut store) = indexed_store();
    seed(&mut store, 300);
    store.flush().expect("flush");
    let scan = plain_scan_store(dir.path());

    for filter in [
        Filter::Eq("path".into(), "f3.txt".into()),
        Filter::And(vec![
            Filter::Eq("source_id".into(), "source-1".into()),
            Filter::NotIn("path".into(), vec!["f1.txt".into(), "f2.txt".into()]),
        ]),
        Filter::In("path".into(), vec!["nothing.txt".into()]),
    ] {
        let query = sv(&[(3, 1.0), (9, 1.0), (21, 1.0)]);
        let a = store
            .query_sparse("m", &query, Some(&filter), 25)
            .expect("indexed");
        let b = scan
            .query_sparse("m", &query, Some(&filter), 25)
            .expect("scan");
        assert_eq!(ranked(&a), ranked(&b), "{filter:?}");
    }
}

#[test]
fn a_write_after_the_build_is_never_missed() {
    let (_dir, mut store) = indexed_store();
    seed(&mut store, 300);
    store.flush().expect("flush builds the index");
    assert!(store.sparse_index_ready().expect("state"));

    store.upsert(&[doc("late", "late.txt")]).expect("upsert");
    store
        .set_sparse("m", &[("late".to_string(), sv(&[(5, 1000.0)]))])
        .expect("set sparse");

    let hits = store
        .query_sparse("m", &sv(&[(5, 1.0)]), None, 3)
        .expect("query after write");
    assert_eq!(hits[0].doc_id, "late", "the stale index must not answer");
    assert_eq!(hits[0].score, 1000.0);
    assert!(
        !store.sparse_index_ready().expect("state"),
        "an index of an older version is not ready"
    );

    store.flush().expect("flush rebuilds");
    assert!(store.sparse_index_ready().expect("state"));
    let again = store
        .query_sparse("m", &sv(&[(5, 1.0)]), None, 3)
        .expect("query");
    assert_eq!(ranked(&again), ranked(&hits));
}

#[test]
fn deleting_and_replacing_rows_changes_the_answer_at_once() {
    let (_dir, mut store) = indexed_store();
    seed(&mut store, 300);
    store.flush().expect("flush");
    let query = sv(&[(2, 1.0), (8, 1.0)]);
    let before = store.query_sparse("m", &query, None, 5).expect("before");
    let top = before[0].doc_id.clone();

    store
        .delete_by_filter(&Filter::Eq("id".into(), top.clone()))
        .expect("delete");

    let after = store.query_sparse("m", &query, None, 5).expect("after");
    assert!(after.iter().all(|hit| hit.doc_id != top), "{after:?}");
}

#[test]
fn a_damaged_index_file_falls_back_to_the_scan() {
    let (dir, mut store) = indexed_store();
    seed(&mut store, 300);
    store.flush().expect("flush");
    let query = sv(&[(3, 1.0), (9, 1.0)]);
    let want = ranked(&store.query_sparse("m", &query, None, 10).expect("good"));

    let file = sparse_index::index_path(dir.path());
    let bytes = std::fs::read(&file).expect("the index file exists");
    std::fs::write(&file, &bytes[..bytes.len() / 2]).expect("truncate it");

    let got = ranked(&store.query_sparse("m", &query, None, 10).expect("fallback"));
    assert_eq!(got, want);
}

#[test]
fn another_model_never_uses_the_index_of_this_one() {
    let (_dir, mut store) = indexed_store();
    seed(&mut store, 300);
    store.flush().expect("flush");

    let hits = store
        .query_sparse("other-model", &sv(&[(3, 1.0)]), None, 5)
        .expect("query");

    assert!(hits.is_empty());
}

#[test]
fn a_table_below_the_minimum_keeps_no_index() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut store = LanceDbStore::open_with_indexing(
        dir.path(),
        4,
        IndexingConfig {
            sparse_index_min_rows: 1000,
            ..IndexingConfig::default()
        },
    )
    .expect("store");
    seed(&mut store, 50);
    store.flush().expect("flush");

    assert!(!store.sparse_index_ready().expect("state"));
    assert!(!store
        .query_sparse("m", &sv(&[(3, 1.0)]), None, 5)
        .expect("scan")
        .is_empty());
}

#[test]
fn turning_the_option_off_removes_the_index_and_scans() {
    let (dir, mut store) = indexed_store();
    seed(&mut store, 300);
    store.flush().expect("flush");
    assert!(store.sparse_index_ready().expect("state"));
    drop(store);

    let mut store = plain_scan_store(dir.path());
    store.flush().expect("flush with the option off");

    assert!(!sparse_index::index_path(dir.path()).exists());
    assert!(!store
        .query_sparse("m", &sv(&[(3, 1.0)]), None, 5)
        .expect("scan")
        .is_empty());
}

#[test]
fn no_index_is_built_while_rows_still_wait_for_their_sparse_vector() {
    let (_dir, mut store) = indexed_store();
    let rows = seed(&mut store, 300);
    store
        .upsert(&[doc("fresh", "fresh.txt")])
        .expect("upsert a row with no sparse vector");
    store.flush().expect("flush before the sparse phase");
    assert!(
        !store.sparse_index_ready().expect("state"),
        "an index over a half-encoded table is wasted work"
    );

    store
        .set_sparse("m", &[("fresh".to_string(), sv(&[(1, 1.0)]))])
        .expect("encode it");
    store.flush().expect("flush after the sparse phase");
    assert!(store.sparse_index_ready().expect("state"));
    assert_eq!(store.count_missing_sparse("m").expect("missing"), 0);
    assert_eq!(rows.len(), 300);
}

#[test]
fn a_reader_opened_beside_a_writer_never_returns_a_newer_or_older_answer() {
    let (dir, mut writer) = indexed_store();
    seed(&mut writer, 300);
    writer.flush().expect("flush");
    let reader =
        LanceDbStore::open_readonly(dir.path(), 4, IndexingConfig::default()).expect("reader");
    let query = sv(&[(3, 1.0), (9, 1.0)]);
    let pinned = ranked(&reader.query_sparse("m", &query, None, 10).expect("reader"));

    writer
        .set_sparse("m", &[("d00001".to_string(), sv(&[(3, 900.0)]))])
        .expect("write after the reader opened");
    writer.flush().expect("flush");

    let again = ranked(&reader.query_sparse("m", &query, None, 10).expect("reader"));
    assert_eq!(again, pinned);
    let fresh =
        LanceDbStore::open_readonly(dir.path(), 4, IndexingConfig::default()).expect("new reader");
    let newest = fresh.query_sparse("m", &query, None, 10).expect("fresh");
    assert_eq!(newest[0].doc_id, "d00001");
}

#[test]
fn bm25_fts_index_coexists_with_sparse_and_matches_scan() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut store = LanceDbStore::open_with_indexing(
        dir.path(),
        4,
        IndexingConfig {
            sparse_index_min_rows: 1,
            sparse_index_memory_postings: 32,
            bm25_index_min_rows: 1,
            bm25_language: "multilingual".to_string(),
            ..IndexingConfig::default()
        },
    )
    .expect("open store");

    let samples = [
        (
            "doc-en",
            "Rust systems programming and BM25 inverted index ERR_404",
        ),
        ("doc-ko", "환불정책과배송안내입니다 서울맛집추천 빠른 배송"),
        ("doc-ja", "関西国際空港限定トートバッグの販売情報"),
        ("doc-zh", "我们中出了一个叛徒 分布式全文检索系统"),
        ("doc-ar", "والكتاب في المدرسة العربية للبحث"),
        ("doc-mix", "Rust BM25 환불 関西国際空港 叛徒 ERR_404"),
    ];
    let mut docs = Vec::new();
    for i in 0..80 {
        let (tag, body) = samples[i % samples.len()];
        docs.push(Document {
            id: format!("bm-{i:04}"),
            embedding: vec![1.0, 0.0, 0.0, 0.0],
            text: format!("{tag} item-{i} {body}"),
            source_id: "source-1".to_string(),
            path: format!("{tag}-{i}.md"),
            chunk_schema_id: "schema-1".to_string(),
            chunk_type: "text".to_string(),
            heading_path: String::new(),
            content_hash: format!("h-{i}"),
            seen_token: "t".to_string(),
        });
    }
    store.upsert(&docs).expect("upsert");
    let sparse_rows: Vec<(String, SparseVector)> = docs
        .iter()
        .enumerate()
        .map(|(i, d)| (d.id.clone(), sv(&[((i % 10 + 1) as u32, 1.5)])))
        .collect();
    store.set_sparse("m", &sparse_rows).expect("set sparse");
    store.flush().expect("flush builds both indexes");

    assert!(store.sparse_index_ready().expect("sparse ready"));
    assert!(store.bm25_index_ready().expect("bm25 ready"));
    assert!(dir.path().join("sparse-index.inv").exists());
    assert!(!dir.path().join("bm25-index.inv").exists());
    assert!(store
        .index_names()
        .expect("index names")
        .iter()
        .any(|name| name.contains(BM25_TOKENS_COLUMN)));

    let state = store.index_state().expect("index state");
    assert!(state.sparse_indexed);
    assert!(state.bm25_indexed);

    let scan_store = LanceDbStore::open_with_indexing(
        dir.path(),
        4,
        IndexingConfig {
            bm25_inverted_index: false,
            bm25_language: "multilingual".to_string(),
            ..IndexingConfig::default()
        },
    )
    .expect("open scan store");
    assert!(!scan_store.bm25_index_ready().expect("scan has no index"));

    let src_filter = Filter::Eq("source_id".into(), "source-1".into());
    for query_text in [
        "Rust BM25",
        "환불 정책",
        "関西国際空港",
        "叛徒",
        "كتاب",
        "ERR_404",
        "item-42",
    ] {
        let indexed = store
            .query_bm25(query_text, "multilingual", Some(&src_filter), 10)
            .expect("indexed bm25");
        let scanned = scan_store
            .query_bm25(query_text, "multilingual", Some(&src_filter), 10)
            .expect("scan bm25");
        assert!(!indexed.is_empty(), "expected hits for {query_text:?}");
        assert_eq!(
            indexed.len(),
            scanned.len(),
            "hit count mismatch for {query_text:?}"
        );
        assert_eq!(
            indexed[0].doc_id, scanned[0].doc_id,
            "bm25 top-1 mismatch for {query_text:?}"
        );
        for (a, b) in indexed.iter().zip(scanned.iter()) {
            assert!(
                (a.score - b.score).abs() < 1e-3,
                "bm25 score mismatch for {query_text:?} ({} vs {}): fts={} scan={}",
                a.doc_id,
                b.doc_id,
                a.score,
                b.score
            );
        }
    }

    let path_filter = Filter::And(vec![
        src_filter.clone(),
        Filter::Eq("path".into(), "doc-en-42.md".into()),
    ]);
    let filtered = store
        .query_bm25("Rust BM25", "multilingual", Some(&path_filter), 5)
        .expect("filtered bm25");
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].doc_id, "bm-0042");

    let mut disabled = LanceDbStore::open_with_indexing(
        dir.path(),
        4,
        IndexingConfig {
            bm25_inverted_index: false,
            bm25_language: "multilingual".to_string(),
            ..IndexingConfig::default()
        },
    )
    .expect("open disabled");
    disabled.flush().expect("flush drops fts index");
    assert!(!disabled
        .index_names()
        .expect("index names")
        .iter()
        .any(|name| name.contains(BM25_TOKENS_COLUMN)));
    assert!(!disabled.bm25_index_ready().expect("not ready"));
}

#[test]
fn bm25_fts_appends_incrementally_across_batches_and_merges_on_optimize() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut store = LanceDbStore::open_with_indexing(
        dir.path(),
        4,
        IndexingConfig {
            bm25_index_min_rows: 1,
            bm25_language: "multilingual".to_string(),
            ..IndexingConfig::default()
        },
    )
    .expect("open store");

    for batch_idx in 0..10 {
        let mut docs = Vec::new();
        for i in 0..8 {
            let id = format!("b{batch_idx:02}-{i:02}");
            docs.push(Document {
                id: id.clone(),
                embedding: vec![1.0, 0.0, 0.0, 0.0],
                text: format!("batch{batch_idx} marker{batch_idx}x{i} 환불정책 시스템 검색 테스트"),
                source_id: "source-1".to_string(),
                path: format!("b{batch_idx:02}/f{i:02}.md"),
                chunk_schema_id: "schema-1".to_string(),
                chunk_type: "text".to_string(),
                heading_path: String::new(),
                content_hash: format!("hash-{id}"),
                seen_token: "t".to_string(),
            });
        }
        store.upsert(&docs).expect("upsert batch");
        store.flush().expect("incremental flush");
        assert!(store.bm25_index_ready().expect("ready after batch"));
    }

    let src_filter = Filter::Eq("source_id".into(), "source-1".into());
    let first_hit = store
        .query_bm25("marker0x0", "multilingual", Some(&src_filter), 5)
        .expect("query earliest batch");
    assert_eq!(first_hit.len(), 1);
    assert_eq!(first_hit[0].doc_id, "b00-00");

    let last_hit = store
        .query_bm25("marker9x7", "multilingual", Some(&src_filter), 5)
        .expect("query latest batch");
    assert_eq!(last_hit.len(), 1);
    assert_eq!(last_hit[0].doc_id, "b09-07");

    let other_source = Filter::Eq("source_id".into(), "other-source".into());
    let none_hit = store
        .query_bm25("marker9x7", "multilingual", Some(&other_source), 5)
        .expect("query non-matching source");
    assert!(none_hit.is_empty());

    let path_filter = Filter::And(vec![
        src_filter.clone(),
        Filter::Eq("path".into(), "b09/f07.md".into()),
    ]);
    let path_hit = store
        .query_bm25("환불", "multilingual", Some(&path_filter), 5)
        .expect("query latest batch with path filter");
    assert_eq!(path_hit.len(), 1);
    assert_eq!(path_hit[0].doc_id, "b09-07");

    store
        .delete_by_filter(&Filter::Eq("id".into(), "b00-00".into()))
        .expect("delete doc");
    let after_delete = store
        .query_bm25("marker0x0", "multilingual", Some(&src_filter), 5)
        .expect("query deleted");
    assert!(after_delete.is_empty());

    store.optimize().expect("optimize merges delta segments");
    assert!(store.bm25_index_ready().expect("ready after optimize"));
    let post_opt = store
        .query_bm25("marker9x7 환불", "multilingual", Some(&src_filter), 5)
        .expect("query after optimize");
    assert_eq!(post_opt[0].doc_id, "b09-07");
}

#[test]
fn legacy_bm25_sidecar_is_removed_and_backfilled_to_lancedb_fts() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let mut legacy = LanceDbStore::open_with_indexing(
            dir.path(),
            4,
            IndexingConfig {
                bm25_inverted_index: false,
                bm25_index_min_rows: 1,
                bm25_language: "multilingual".to_string(),
                ..IndexingConfig::default()
            },
        )
        .expect("open legacy");
        let docs = vec![
            Document {
                id: "old-1".to_string(),
                embedding: vec![1.0, 0.0, 0.0, 0.0],
                text: "환불정책과배송안내입니다".to_string(),
                source_id: "source-1".to_string(),
                path: "old-1.md".to_string(),
                chunk_schema_id: "schema-1".to_string(),
                chunk_type: "text".to_string(),
                heading_path: String::new(),
                content_hash: "h1".to_string(),
                seen_token: "t".to_string(),
            },
            Document {
                id: "old-2".to_string(),
                embedding: vec![1.0, 0.0, 0.0, 0.0],
                text: "Rust inverted index architecture".to_string(),
                source_id: "source-1".to_string(),
                path: "old-2.md".to_string(),
                chunk_schema_id: "schema-1".to_string(),
                chunk_type: "text".to_string(),
                heading_path: String::new(),
                content_hash: "h2".to_string(),
                seen_token: "t".to_string(),
            },
        ];
        legacy.upsert(&docs).expect("upsert without tokens");
        legacy.flush().expect("flush legacy");
    }
    let legacy_sidecar = dir.path().join("bm25-index.inv");
    std::fs::write(&legacy_sidecar, b"legacy bm25 bytes").expect("write fake sidecar");

    let mut upgraded = LanceDbStore::open_with_indexing(
        dir.path(),
        4,
        IndexingConfig {
            bm25_inverted_index: true,
            bm25_index_min_rows: 1,
            bm25_language: "multilingual".to_string(),
            ..IndexingConfig::default()
        },
    )
    .expect("open upgraded");
    assert!(!upgraded.bm25_index_ready().expect("not ready before flush"));
    upgraded.flush().expect("flush backfills and builds fts");

    assert!(!legacy_sidecar.exists());
    assert!(upgraded.bm25_index_ready().expect("ready after flush"));
    let hit = upgraded
        .query_bm25("환불 정책", "multilingual", None, 5)
        .expect("query migrated ko");
    assert_eq!(hit.len(), 1);
    assert_eq!(hit[0].doc_id, "old-1");
}
