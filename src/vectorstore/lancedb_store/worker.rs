use super::inner::LanceDbInner;
use super::{to_store_error, IndexingConfig};
use crate::error::Result;
use crate::hardware::Hardware;
use crate::sparse::SparseVector;
use crate::types::IndexState;
use crate::vectorstore::{Document, DocumentUpdate, Filter, QueryHit, SparseTarget, StoredChunk};
use std::collections::HashMap;
use std::sync::{mpsc, Arc};
use tokio::sync::{mpsc as async_mpsc, RwLock};

pub(super) type Resp<T> = mpsc::Sender<Result<T>>;

pub(super) enum Command {
    Upsert(Vec<Document>, Resp<()>),
    Update(Vec<DocumentUpdate>, Resp<()>),
    Fetch(Vec<String>, Resp<Vec<Document>>),
    FetchEmbeddingsByContentHash(Vec<String>, Resp<HashMap<String, Vec<f32>>>),
    Documents(Resp<Vec<Document>>),
    ScanChunks(Option<String>, usize, Resp<Vec<StoredChunk>>),
    ExistingIds(Vec<String>, Resp<std::collections::HashSet<String>>),
    InsertNew(Vec<Document>, Resp<()>),
    InsertNewChunks(Vec<StoredChunk>, Resp<()>),
    Delete(Filter, Resp<usize>),
    Query {
        vector: Vec<f32>,
        filter: Option<Filter>,
        topk: usize,
        resp: Resp<Vec<QueryHit>>,
    },
    RowsMissingSparse {
        model: String,
        scope: Option<Filter>,
        limit: usize,
        resp: Resp<Vec<SparseTarget>>,
    },
    CountMissingSparse(String, Resp<usize>),
    SetSparse {
        model: String,
        rows: Vec<(String, SparseVector)>,
        resp: Resp<()>,
    },
    FetchSparseByContentHash {
        model: String,
        hashes: Vec<String>,
        resp: Resp<HashMap<String, SparseVector>>,
    },
    QuerySparse {
        model: String,
        vector: SparseVector,
        filter: Option<Filter>,
        topk: usize,
        resp: Resp<Vec<QueryHit>>,
    },
    QueryBm25 {
        query: String,
        language: String,
        filter: Option<Filter>,
        topk: usize,
        resp: Resp<Vec<QueryHit>>,
    },
    Flush(Resp<()>),
    Optimize(Resp<()>),
    Checkpoint(Resp<()>),
    FragmentCount(Resp<usize>),
    DocCount(Resp<usize>),
    AllPaths(Resp<Vec<String>>),
    IndexNames(Resp<Vec<String>>),
    IndexState(Resp<IndexState>),
    SparseIndexReady(Resp<bool>),
    Bm25IndexReady(Resp<bool>),
    Shutdown,
}

pub(super) fn run_worker(
    uri: String,
    dim: usize,
    indexing: IndexingConfig,
    read_only: bool,
    mut cmd_rx: async_mpsc::UnboundedReceiver<Command>,
    init_tx: mpsc::Sender<Result<()>>,
) {
    let hw = Hardware::probe();
    let workers = if read_only && hw.cores > 2 {
        hw.tokio_worker_threads().min(3)
    } else {
        1
    };
    let rt = if workers > 1 {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(workers)
            .enable_all()
            .build()
            .map_err(to_store_error)
    } else {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(to_store_error)
    };
    let rt = match rt {
        Ok(rt) => rt,
        Err(error) => {
            let _ = init_tx.send(Err(error));
            return;
        }
    };

    rt.block_on(async move {
        let inner = match LanceDbInner::open(&uri, dim, indexing, read_only).await {
            Ok(inner) => Arc::new(RwLock::new(inner)),
            Err(error) => {
                let _ = init_tx.send(Err(error));
                return;
            }
        };

        if init_tx.send(Ok(())).is_err() {
            return;
        }

        while let Some(command) = cmd_rx.recv().await {
            match command {
                Command::Query {
                    vector,
                    filter,
                    topk,
                    resp,
                } => {
                    let guard = Arc::clone(&inner).read_owned().await;
                    tokio::spawn(async move {
                        let res = guard.query(vector, filter, topk).await;
                        send_response(resp, res);
                    });
                }
                Command::QuerySparse {
                    model,
                    vector,
                    filter,
                    topk,
                    resp,
                } => {
                    let guard = Arc::clone(&inner).read_owned().await;
                    tokio::spawn(async move {
                        let res = guard.query_sparse(model, vector, filter, topk).await;
                        send_response(resp, res);
                    });
                }
                Command::QueryBm25 {
                    query,
                    language,
                    filter,
                    topk,
                    resp,
                } => {
                    let guard = Arc::clone(&inner).read_owned().await;
                    tokio::spawn(async move {
                        let res = guard.query_bm25(query, language, filter, topk).await;
                        send_response(resp, res);
                    });
                }
                Command::Upsert(docs, resp) => {
                    let mut guard = inner.write().await;
                    send_response(resp, guard.upsert(docs).await);
                }
                Command::Update(updates, resp) => {
                    let mut guard = inner.write().await;
                    send_response(resp, guard.update(updates).await);
                }
                Command::Fetch(ids, resp) => {
                    let guard = inner.read().await;
                    send_response(resp, guard.fetch(ids).await);
                }
                Command::FetchEmbeddingsByContentHash(hashes, resp) => {
                    let guard = inner.read().await;
                    send_response(resp, guard.fetch_embeddings_by_content_hash(hashes).await);
                }
                Command::Documents(resp) => {
                    let guard = inner.read().await;
                    send_response(resp, guard.documents().await);
                }
                Command::ScanChunks(after, limit, resp) => {
                    let guard = inner.read().await;
                    send_response(resp, guard.scan_chunks(after, limit).await);
                }
                Command::ExistingIds(ids, resp) => {
                    let guard = inner.read().await;
                    send_response(resp, guard.existing_ids(ids).await);
                }
                Command::InsertNew(docs, resp) => {
                    let mut guard = inner.write().await;
                    send_response(resp, guard.insert_new(docs).await);
                }
                Command::InsertNewChunks(chunks, resp) => {
                    let mut guard = inner.write().await;
                    send_response(resp, guard.insert_new_chunks(chunks).await);
                }
                Command::Delete(filter, resp) => {
                    let mut guard = inner.write().await;
                    send_response(resp, guard.delete_by_filter(filter).await);
                }
                Command::RowsMissingSparse {
                    model,
                    scope,
                    limit,
                    resp,
                } => {
                    let guard = inner.read().await;
                    send_response(resp, guard.rows_missing_sparse(model, scope, limit).await);
                }
                Command::CountMissingSparse(model, resp) => {
                    let guard = inner.read().await;
                    send_response(resp, guard.count_missing_sparse(model).await);
                }
                Command::SetSparse { model, rows, resp } => {
                    let mut guard = inner.write().await;
                    send_response(resp, guard.set_sparse(model, rows).await);
                }
                Command::FetchSparseByContentHash {
                    model,
                    hashes,
                    resp,
                } => {
                    let guard = inner.read().await;
                    send_response(
                        resp,
                        guard.fetch_sparse_by_content_hash(model, hashes).await,
                    );
                }
                Command::Flush(resp) => {
                    let mut guard = inner.write().await;
                    send_response(resp, guard.flush().await);
                }
                Command::Optimize(resp) => {
                    let mut guard = inner.write().await;
                    send_response(resp, guard.optimize().await);
                }
                Command::Checkpoint(resp) => {
                    let mut guard = inner.write().await;
                    send_response(resp, guard.checkpoint().await);
                }
                Command::FragmentCount(resp) => {
                    let guard = inner.read().await;
                    send_response(resp, guard.fragment_count().await);
                }
                Command::DocCount(resp) => {
                    let guard = inner.read().await;
                    send_response(resp, guard.doc_count().await);
                }
                Command::AllPaths(resp) => {
                    let guard = inner.read().await;
                    send_response(resp, guard.all_paths().await);
                }
                Command::IndexNames(resp) => {
                    let guard = inner.read().await;
                    send_response(resp, guard.index_names().await);
                }
                Command::IndexState(resp) => {
                    let guard = inner.read().await;
                    send_response(resp, guard.index_state().await);
                }
                Command::SparseIndexReady(resp) => {
                    let guard = inner.read().await;
                    send_response(resp, guard.sparse_index_ready().await);
                }
                Command::Bm25IndexReady(resp) => {
                    let guard = inner.read().await;
                    send_response(resp, guard.bm25_index_ready().await);
                }
                Command::Shutdown => break,
            }
        }
    });
}

fn send_response<T>(resp: Resp<T>, result: Result<T>) {
    let _ = resp.send(result);
}
