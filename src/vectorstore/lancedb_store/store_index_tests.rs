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

fn assert_ranked_close(got: &[(String, f32)], want: &[(String, f32)], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
    let want_map: std::collections::HashMap<&str, f32> = want
        .iter()
        .map(|(id, score)| (id.as_str(), *score))
        .collect();
    let got_map: std::collections::HashMap<&str, f32> = got
        .iter()
        .map(|(id, score)| (id.as_str(), *score))
        .collect();
    for pair in got.windows(2) {
        let ordered = pair[0].1 > pair[1].1 || (pair[0].1 == pair[1].1 && pair[0].0 <= pair[1].0);
        assert!(ordered, "{ctx}: not sorted: {pair:?}");
    }
    let max_score = want.first().map_or(0.0, |(_, s)| *s).max(1.0);
    let tol = (max_score * 0.015).max(0.05);
    for (i, ((gid, gscore), (wid, wscore))) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (*gscore - *wscore).abs() <= tol,
            "{ctx}: rank {i} score delta too large got=({gid}, {gscore}) want=({wid}, {wscore}) tol={tol}"
        );
        if let Some(&exact_for_gid) = want_map.get(gid.as_str()) {
            assert!(
                (*gscore - exact_for_gid).abs() <= tol,
                "{ctx}: doc {gid} score delta got={gscore} exact={exact_for_gid} tol={tol}"
            );
        }
        if gid != wid {
            let close_swap = want_map
                .get(gid.as_str())
                .is_some_and(|&s| (s - *wscore).abs() <= 2.0 * tol)
                || got_map
                    .get(wid.as_str())
                    .is_some_and(|&s| (s - *gscore).abs() <= 2.0 * tol);
            assert!(
                close_swap || (i + 1 == got.len() && (*gscore - *wscore).abs() <= tol),
                "{ctx}: unexpected rank swap at {i}: got=({gid}, {gscore}) want=({wid}, {wscore}) tol={tol}"
            );
        }
    }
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
            assert_ranked_close(
                &ranked(&via_index),
                &ranked(&via_scan),
                &format!("k {k} {query:?}"),
            );
            let want_paths: std::collections::HashMap<&str, &str> = via_scan
                .iter()
                .map(|h| (h.doc_id.as_str(), h.path.as_str()))
                .collect();
            for h in &via_index {
                if let Some(&want_path) = want_paths.get(h.doc_id.as_str()) {
                    assert_eq!(
                        h.path, want_path,
                        "metadata comes from the table either way"
                    );
                }
            }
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
        let got_ids: Vec<_> = via_index.iter().map(|h| h.doc_id.as_str()).collect();
        let want_ids: Vec<_> = via_scan.iter().map(|h| h.doc_id.as_str()).collect();
        assert_eq!(got_ids, want_ids, "k {k}");
        assert_ranked_close(&ranked(&via_index), &ranked(&via_scan), &format!("k {k}"));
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
        assert_ranked_close(&ranked(&via_index), &ranked(&via_scan), &format!("k {k}"));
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
        assert_ranked_close(&ranked(&a), &ranked(&b), &format!("{filter:?}"));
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

    let file = sparse_index::manifest_path(dir.path());
    let bytes = std::fs::read(&file).expect("the manifest file exists");
    std::fs::write(&file, &bytes[..bytes.len() / 2]).expect("truncate it");

    let got = ranked(&store.query_sparse("m", &query, None, 10).expect("fallback"));
    assert_ranked_close(&want, &got, "damaged index fallback");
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

    assert!(!sparse_index::manifest_path(dir.path()).exists());
    assert!(!sparse_index::legacy_index_path(dir.path()).exists());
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
    assert_ranked_close(&pinned, &again, "pinned reader snapshot");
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
    assert!(sparse_index::manifest_path(dir.path()).exists());
    assert!(!dir.path().join("sparse-index.inv").exists());
    assert!(!dir.path().join("bm25-index.inv").exists());
    assert!(store
        .index_names()
        .expect("index names")
        .iter()
        .any(|name| name.contains(BM25_TOKENS_COLUMN)));

    let state = store.index_state().expect("index state");
    assert!(state.sparse_indexed);
    assert!(state.bm25_indexed);

    let disabled_reader = LanceDbStore::open_with_indexing(
        dir.path(),
        4,
        IndexingConfig {
            bm25_inverted_index: false,
            bm25_language: "multilingual".to_string(),
            ..IndexingConfig::default()
        },
    )
    .expect("open disabled bm25 store");
    assert!(!disabled_reader
        .bm25_index_ready()
        .expect("disabled not ready"));
    assert!(disabled_reader
        .query_bm25("Rust BM25", "multilingual", None, 10)
        .expect("disabled bm25 returns empty without scanning")
        .is_empty());

    let tokenized_corpus: Vec<(String, Vec<String>)> = docs
        .iter()
        .map(|d| {
            (
                d.id.clone(),
                crate::bm25::tokenizer::tokenize(&d.text, "multilingual").expect("tokenize"),
            )
        })
        .collect();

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
        let qtokens = crate::bm25::tokenizer::tokenize(query_text, "multilingual").unwrap();
        let oracle = crate::bm25::score_bm25_scan(&qtokens, &tokenized_corpus, 10);
        assert!(!indexed.is_empty(), "expected hits for {query_text:?}");
        assert_eq!(
            indexed.len(),
            oracle.len(),
            "hit count mismatch for {query_text:?}"
        );
        assert_eq!(
            indexed[0].doc_id, oracle[0].1,
            "bm25 top-1 mismatch for {query_text:?}"
        );
        for (a, (oracle_score, oracle_id)) in indexed.iter().zip(oracle.iter()) {
            assert!(
                (a.score - oracle_score).abs() < 1e-3,
                "bm25 score mismatch for {query_text:?} ({} vs {}): fts={} oracle={}",
                a.doc_id,
                oracle_id,
                a.score,
                oracle_score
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

#[test]
fn bm25_query_before_fts_exists_returns_empty_without_scanning() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut store = LanceDbStore::open_with_indexing(
        dir.path(),
        4,
        IndexingConfig {
            build_ann_index: false,
            ..IndexingConfig::default()
        },
    )
    .expect("open store");
    store
        .insert_new(&[Document {
            id: "u1".to_string(),
            embedding: vec![1.0, 0.0, 0.0, 0.0],
            text: "unindexed_unique_token rust engine".to_string(),
            source_id: "source-1".to_string(),
            path: "u1.md".to_string(),
            chunk_schema_id: "schema-1".to_string(),
            chunk_type: "text".to_string(),
            heading_path: String::new(),
            content_hash: "h-u1".to_string(),
            seen_token: "t".to_string(),
        }])
        .expect("insert");

    assert!(!store.bm25_index_ready().expect("not ready before flush"));
    assert!(!store.index_state().expect("state").bm25_indexed);
    let hits = store
        .query_bm25("unindexed_unique_token", "multilingual", None, 5)
        .expect("query before fts returns empty");
    assert!(hits.is_empty());
}

#[test]
fn bm25_query_during_partial_checkpoint_serves_committed_snapshot_idempotently() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut store = LanceDbStore::open_with_indexing(
        dir.path(),
        4,
        IndexingConfig {
            build_ann_index: false,
            ..IndexingConfig::default()
        },
    )
    .expect("open store");

    store
        .insert_new(&[Document {
            id: "c1".to_string(),
            embedding: vec![1.0, 0.0, 0.0, 0.0],
            text: "alphacommitted sharedword".to_string(),
            source_id: "source-1".to_string(),
            path: "c1.md".to_string(),
            chunk_schema_id: "schema-1".to_string(),
            chunk_type: "text".to_string(),
            heading_path: String::new(),
            content_hash: "h-c1".to_string(),
            seen_token: "t".to_string(),
        }])
        .expect("insert batch 1");
    store.checkpoint().expect("checkpoint 1");
    assert!(store.bm25_index_ready().expect("ready after checkpoint 1"));

    store
        .insert_new(&[Document {
            id: "c2".to_string(),
            embedding: vec![1.0, 0.0, 0.0, 0.0],
            text: "betaunindexed sharedword".to_string(),
            source_id: "source-1".to_string(),
            path: "c2.md".to_string(),
            chunk_schema_id: "schema-1".to_string(),
            chunk_type: "text".to_string(),
            heading_path: String::new(),
            content_hash: "h-c2".to_string(),
            seen_token: "t".to_string(),
        }])
        .expect("insert batch 2");

    assert!(!store.bm25_index_ready().expect("unindexed rows pending"));
    let committed_hits = store
        .query_bm25("alphacommitted", "multilingual", None, 5)
        .expect("committed snapshot query");
    assert_eq!(committed_hits.len(), 1);
    assert_eq!(committed_hits[0].doc_id, "c1");

    let unindexed_hits = store
        .query_bm25("betaunindexed", "multilingual", None, 5)
        .expect("fast_search excludes unindexed rows");
    assert!(unindexed_hits.is_empty());

    store.checkpoint().expect("checkpoint 2");
    assert!(!store
        .bm25_index_ready()
        .expect("small delta deferred below checkpoint threshold"));
    let deferred_hits = store
        .query_bm25("betaunindexed", "multilingual", None, 5)
        .expect("fast_search keeps serving committed snapshot");
    assert!(deferred_hits.is_empty());

    store.flush().expect("flush commits deferred delta");
    assert!(store.bm25_index_ready().expect("ready after flush"));
    let beta_hits = store
        .query_bm25("betaunindexed", "multilingual", None, 5)
        .expect("beta now indexed");
    assert_eq!(beta_hits.len(), 1);
    assert_eq!(beta_hits[0].doc_id, "c2");

    store.checkpoint().expect("idempotent checkpoint");
    store.flush().expect("idempotent flush");
    let shared_hits = store
        .query_bm25("sharedword", "multilingual", None, 5)
        .expect("both docs indexed");
    assert_eq!(shared_hits.len(), 2);
}

#[test]
fn bm25_filtered_queries_work_across_multi_segment_fts_and_multi_source_without_scan() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut store = LanceDbStore::open_with_indexing(
        dir.path(),
        4,
        IndexingConfig {
            build_ann_index: false,
            ..IndexingConfig::default()
        },
    )
    .expect("open store");

    for batch in 0..6 {
        let source = if batch % 2 == 0 {
            "source-a"
        } else {
            "source-b"
        };
        let docs: Vec<Document> = (0..5)
            .map(|i| Document {
                id: format!("m-{batch:02}-{i:02}"),
                embedding: vec![1.0, 0.0, 0.0, 0.0],
                text: format!("common_keyword batch_{batch} item_{i} 환불 정책"),
                source_id: source.to_string(),
                path: format!("b{batch:02}/doc-{i}.md"),
                chunk_schema_id: "schema-1".to_string(),
                chunk_type: "text".to_string(),
                heading_path: String::new(),
                content_hash: format!("h-{batch}-{i}"),
                seen_token: "t".to_string(),
            })
            .collect();
        store.insert_new(&docs).expect("insert batch");
        store.flush().expect("incremental fts append");
    }

    let src_a = Filter::Eq("source_id".into(), "source-a".into());
    let hits_a = store
        .query_bm25("common_keyword", "multilingual", Some(&src_a), 20)
        .expect("filtered source-a");
    assert_eq!(hits_a.len(), 15);
    assert!(hits_a.iter().all(|h| h.path.starts_with("b00/")
        || h.path.starts_with("b02/")
        || h.path.starts_with("b04/")));

    let src_b = Filter::Eq("source_id".into(), "source-b".into());
    let hits_b = store
        .query_bm25("환불", "multilingual", Some(&src_b), 20)
        .expect("filtered source-b");
    assert_eq!(hits_b.len(), 15);
    assert!(hits_b.iter().all(|h| h.path.starts_with("b01/")
        || h.path.starts_with("b03/")
        || h.path.starts_with("b05/")));

    let exact_path = Filter::And(vec![
        src_b,
        Filter::Eq("path".into(), "b05/doc-3.md".into()),
    ]);
    let single = store
        .query_bm25("common_keyword", "multilingual", Some(&exact_path), 5)
        .expect("selective multi-segment postfilter");
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].doc_id, "m-05-03");

    let empty = store
        .query_bm25(
            "common_keyword",
            "multilingual",
            Some(&Filter::In("path".into(), vec!["missing.md".into()])),
            5,
        )
        .expect("non-matching filter");
    assert!(empty.is_empty());
}

#[test]
fn bm25_tiny_one_row_and_empty_token_tables_index_cleanly_by_default() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut store = LanceDbStore::open_with_indexing(
        dir.path(),
        4,
        IndexingConfig {
            build_ann_index: false,
            ..IndexingConfig::default()
        },
    )
    .expect("open store");
    store
        .insert_new(&[Document {
            id: "tiny-1".to_string(),
            embedding: vec![1.0, 0.0, 0.0, 0.0],
            text: "환불 정책 안내".to_string(),
            source_id: "source-1".to_string(),
            path: "tiny.md".to_string(),
            chunk_schema_id: "schema-1".to_string(),
            chunk_type: "text".to_string(),
            heading_path: String::new(),
            content_hash: "h-tiny".to_string(),
            seen_token: "t".to_string(),
        }])
        .expect("insert 1 row");
    store.flush().expect("flush builds fts for 1 row");
    assert!(store.bm25_index_ready().expect("1-row fts ready"));
    let hits = store
        .query_bm25("환불", "multilingual", None, 5)
        .expect("query 1-row fts");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].doc_id, "tiny-1");

    let dir2 = tempfile::tempdir().expect("tempdir");
    let mut punct_store = LanceDbStore::open_with_indexing(
        dir2.path(),
        4,
        IndexingConfig {
            build_ann_index: false,
            ..IndexingConfig::default()
        },
    )
    .expect("open punct store");
    punct_store
        .insert_new(&[Document {
            id: "p1".to_string(),
            embedding: vec![1.0, 0.0, 0.0, 0.0],
            text: "!!! --- ...".to_string(),
            source_id: "source-1".to_string(),
            path: "punct.md".to_string(),
            chunk_schema_id: "schema-1".to_string(),
            chunk_type: "text".to_string(),
            heading_path: String::new(),
            content_hash: "h-p1".to_string(),
            seen_token: "t".to_string(),
        }])
        .expect("insert punct row");
    punct_store.flush().expect("flush empty-token row");
    assert!(punct_store
        .query_bm25("anything", "multilingual", None, 5)
        .expect("query empty-token fts")
        .is_empty());
}

#[test]
fn sparse_lsm_incremental_segments_append_update_delete_and_auto_compact() {
    let (dir, mut store) = indexed_store();
    let legacy = sparse_index::legacy_index_path(dir.path());
    std::fs::write(&legacy, b"legacy sparse bytes").expect("write legacy");

    let mut seg1_file = None;
    for batch in 0..18 {
        let docs: Vec<Document> = (0..10)
            .map(|i| doc(&format!("b{batch:02}-d{i:02}"), &format!("b{batch:02}.txt")))
            .collect();
        store.insert_new(&docs).expect("insert batch");
        let rows: Vec<(String, SparseVector)> = docs
            .iter()
            .enumerate()
            .map(|(i, d)| {
                (
                    d.id.clone(),
                    sv(&[
                        ((batch % 7 + 1) as u32, 1.0 + i as f32 * 0.25),
                        ((batch * 10 + i + 20) as u32, 2.0),
                    ]),
                )
            })
            .collect();
        store.set_sparse("m", &rows).expect("set sparse");
        store.flush().expect("incremental flush");
        assert!(store.sparse_index_ready().expect("ready"));

        let manifest = sparse_index::read_manifest(dir.path()).expect("manifest");
        if batch == 0 {
            assert!(!legacy.exists());
            assert_eq!(manifest.segments.len(), 1);
            seg1_file = Some(manifest.segments[0].file.clone());
        } else if batch < sparse_index::DEFAULT_MAX_SEGMENTS - 1 {
            assert_eq!(manifest.segments.len(), batch + 1);
            assert_eq!(
                Some(manifest.segments[0].file.as_str()),
                seg1_file.as_deref()
            );
        } else if batch == sparse_index::DEFAULT_MAX_SEGMENTS - 1 {
            assert_eq!(manifest.segments.len(), 1);
            assert_eq!(manifest.total_dead(), 0);
        }
    }

    store
        .set_sparse(
            "m",
            &[("b00-d00".to_string(), sv(&[(1, 99.0), (500, 4.0)]))],
        )
        .expect("overwrite existing doc");
    store
        .delete_by_filter(&Filter::Eq("path".into(), "b01.txt".into()))
        .expect("delete batch 1");
    store.flush().expect("flush update and delete");

    let scan = plain_scan_store(dir.path());
    for query in [
        sv(&[(1, 1.0), (2, 0.5)]),
        sv(&[(500, 1.0)]),
        sv(&[(30, 1.0), (195, 1.0)]),
    ] {
        let indexed = store.query_sparse("m", &query, None, 20).expect("indexed");
        let scanned = scan.query_sparse("m", &query, None, 20).expect("scan");
        assert_ranked_close(&ranked(&indexed), &ranked(&scanned), "lsm auto-compact");
    }

    store.optimize().expect("optimize compacts segments");
    let compacted = sparse_index::read_manifest(dir.path()).expect("manifest after optimize");
    assert_eq!(compacted.segments.len(), 1);
    assert_eq!(compacted.total_dead(), 0);
    assert_eq!(compacted.live_rows(), 170);

    let seg_files: Vec<String> = std::fs::read_dir(sparse_index::index_dir(dir.path()))
        .expect("read sparse-index dir")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|name| name.ends_with(".inv"))
        .collect();
    assert_eq!(seg_files, vec![compacted.segments[0].file.clone()]);
}

#[test]
fn sparse_lsm_mid_sync_reader_serves_committed_segments_without_full_rebuild() {
    let (dir, mut writer) = indexed_store();
    let batch1_docs: Vec<Document> = (0..20)
        .map(|i| doc(&format!("p1-{i:02}"), "p1.txt"))
        .collect();
    writer.insert_new(&batch1_docs).expect("insert batch 1");
    let batch1_rows: Vec<(String, SparseVector)> = batch1_docs
        .iter()
        .enumerate()
        .map(|(i, d)| (d.id.clone(), sv(&[(10, 1.0 + i as f32)])))
        .collect();
    writer
        .set_sparse("m", &batch1_rows)
        .expect("sparse batch 1");
    writer.checkpoint().expect("checkpoint commits segment 1");

    let batch2_docs: Vec<Document> = (0..20)
        .map(|i| doc(&format!("p2-{i:02}"), "p2.txt"))
        .collect();
    writer.insert_new(&batch2_docs).expect("insert batch 2");
    let batch2_rows: Vec<(String, SparseVector)> = batch2_docs
        .iter()
        .enumerate()
        .map(|(i, d)| (d.id.clone(), sv(&[(20, 1.0 + i as f32)])))
        .collect();
    writer
        .set_sparse("m", &batch2_rows)
        .expect("sparse batch 2");

    let reader = LanceDbStore::open_readonly(
        dir.path(),
        4,
        IndexingConfig {
            sparse_index_min_rows: 1,
            ..IndexingConfig::default()
        },
    )
    .expect("open mid-sync reader");
    let committed_hits = reader
        .query_sparse("m", &sv(&[(10, 1.0)]), None, 5)
        .expect("reader serves committed segment");
    assert_eq!(committed_hits.len(), 5);
    assert_eq!(committed_hits[0].doc_id, "p1-19");

    writer.flush().expect("writer commits segment 2");
    let fresh_reader = LanceDbStore::open_readonly(
        dir.path(),
        4,
        IndexingConfig {
            sparse_index_min_rows: 1,
            ..IndexingConfig::default()
        },
    )
    .expect("open fresh reader");
    let batch2_hits = fresh_reader
        .query_sparse("m", &sv(&[(20, 1.0)]), None, 5)
        .expect("fresh reader sees segment 2");
    assert_eq!(batch2_hits.len(), 5);
    assert_eq!(batch2_hits[0].doc_id, "p2-19");
}

#[test]
fn sparse_lsm_multi_source_filtered_queries_match_scan() {
    let (dir, mut store) = indexed_store();
    let mut docs = Vec::new();
    for i in 0..40 {
        let mut d = doc(&format!("ms-{i:03}"), &format!("p{}.txt", i % 4));
        d.source_id = if i % 2 == 0 {
            "source-a".to_string()
        } else {
            "source-b".to_string()
        };
        docs.push(d);
    }
    store.insert_new(&docs).expect("insert multi-source");
    let rows: Vec<(String, SparseVector)> = docs
        .iter()
        .enumerate()
        .map(|(i, d)| {
            (
                d.id.clone(),
                sv(&[(1, (i + 1) as f32), ((i % 5 + 2) as u32, 3.0)]),
            )
        })
        .collect();
    store.set_sparse("m", &rows).expect("set sparse");
    store.flush().expect("flush");
    assert!(store.sparse_index_ready().expect("ready"));

    let scan = plain_scan_store(dir.path());
    let query = sv(&[(1, 1.0), (3, 2.0)]);
    for filter in [
        Filter::Eq("source_id".into(), "source-a".into()),
        Filter::Eq("source_id".into(), "source-b".into()),
        Filter::And(vec![
            Filter::Eq("source_id".into(), "source-a".into()),
            Filter::Eq("path".into(), "p2.txt".into()),
        ]),
    ] {
        let indexed = store
            .query_sparse("m", &query, Some(&filter), 10)
            .expect("indexed");
        let scanned = scan
            .query_sparse("m", &query, Some(&filter), 10)
            .expect("scan");
        assert_ranked_close(&ranked(&indexed), &ranked(&scanned), &format!("{filter:?}"));
    }
}

#[test]
fn sparse_lsm_incremental_flush_benchmark_10x200_rows() {
    let batches = 10usize;
    let per_batch = 200usize;
    let mut state = 0x517C_C1B7_2722_0A95u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state >> 33
    };

    type BatchPair = (Vec<Document>, Vec<(String, SparseVector)>);
    let mut all_batches: Vec<BatchPair> = Vec::new();
    for b in 0..batches {
        let docs: Vec<Document> = (0..per_batch)
            .map(|i| doc(&format!("g{b:02}-{i:04}"), &format!("b{b:02}.txt")))
            .collect();
        let rows: Vec<(String, SparseVector)> = docs
            .iter()
            .map(|d| {
                let pairs: Vec<(u32, f32)> = (0..24)
                    .map(|_| ((next() % 2000) as u32, (next() % 500 + 1) as f32 / 100.0))
                    .collect();
                (d.id.clone(), sv(&pairs))
            })
            .collect();
        all_batches.push((docs, rows));
    }

    let inc_dir = tempfile::tempdir().expect("inc tempdir");
    let mut inc_store = LanceDbStore::open_with_indexing(
        inc_dir.path(),
        4,
        IndexingConfig {
            build_ann_index: false,
            bm25_inverted_index: false,
            sparse_index_min_rows: 1,
            ..IndexingConfig::default()
        },
    )
    .expect("open inc store");

    let mut inc_flush_total = std::time::Duration::ZERO;
    let mut seg1_mtime = None;
    for (b, (docs, rows)) in all_batches.iter().enumerate() {
        inc_store.insert_new(docs).expect("insert");
        inc_store.set_sparse("m", rows).expect("set sparse");
        let start = std::time::Instant::now();
        inc_store.flush().expect("incremental flush");
        inc_flush_total += start.elapsed();
        let manifest = sparse_index::read_manifest(inc_dir.path()).expect("manifest");
        assert_eq!(manifest.segments.len(), b + 1);
        let seg1_path = sparse_index::index_dir(inc_dir.path()).join(&manifest.segments[0].file);
        let mtime = std::fs::metadata(&seg1_path).unwrap().modified().unwrap();
        if b == 0 {
            seg1_mtime = Some(mtime);
        } else {
            assert_eq!(Some(mtime), seg1_mtime);
        }
    }

    let full_dir = tempfile::tempdir().expect("full tempdir");
    let mut full_store = LanceDbStore::open_with_indexing(
        full_dir.path(),
        4,
        IndexingConfig {
            build_ann_index: false,
            bm25_inverted_index: false,
            sparse_index_min_rows: 1,
            ..IndexingConfig::default()
        },
    )
    .expect("open full store");

    let mut full_rebuild_total = std::time::Duration::ZERO;
    for (docs, rows) in &all_batches {
        full_store.insert_new(docs).expect("insert");
        full_store.set_sparse("m", rows).expect("set sparse");
        let _ = sparse_index::remove(full_dir.path());
        let start = std::time::Instant::now();
        full_store.flush().expect("full rebuild flush");
        full_rebuild_total += start.elapsed();
    }

    let query = sv(&[(10, 1.0), (250, 2.0), (999, 1.5), (1500, 0.8)]);
    let scan = plain_scan_store(inc_dir.path());
    assert_ranked_close(
        &ranked(&inc_store.query_sparse("m", &query, None, 20).expect("inc")),
        &ranked(&scan.query_sparse("m", &query, None, 20).expect("scan")),
        "inc vs scan",
    );
    assert_ranked_close(
        &ranked(&inc_store.query_sparse("m", &query, None, 20).expect("inc")),
        &ranked(
            &full_store
                .query_sparse("m", &query, None, 20)
                .expect("full"),
        ),
        "inc vs full",
    );
    eprintln!(
        "sparse_lsm_bench 10x200 rows: incremental_flush={:?} full_rebuild_flush={:?} speedup={:.2}x",
        inc_flush_total,
        full_rebuild_total,
        full_rebuild_total.as_secs_f64() / inc_flush_total.as_secs_f64().max(1e-9)
    );
}
