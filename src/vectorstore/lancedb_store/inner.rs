use super::bm25_index;
use super::filters::{
    column_in_filter, filter_to_sql, has_sparse_filter, id_in_filter, missing_sparse_filter,
};
use super::index::{
    bm25_fts_index_ready, bm25_fts_info, compact_if_fragmented, compaction_options,
    drop_bm25_fts_index, maintain_bm25_fts_index, maintain_index, maintain_index_for_optimize,
    maintain_scalar_indexes, needs_compaction, DEFAULT_CHECKPOINT_BM25_UNINDEXED_THRESHOLD,
    DEFAULT_CHECKPOINT_SCALAR_UNINDEXED_THRESHOLD,
};
use super::schema::{
    add_sparse_batch, batch_to_documents, batch_to_fts_hits, batch_to_hash_embeddings,
    batch_to_hash_sparse, batch_to_query_hits, batch_to_scored_hits, batch_to_sparse_targets,
    batch_to_stored_chunks, batch_to_stored_embeddings, bm25_tokens_field, bm25_tokens_to_batch,
    chunks_to_batch, count_sparse_batch, dedupe_chunks, dedupe_documents, docs_to_batch,
    missing_compression_metadata_updates, schema, score_sparse_batch, sparse_fields,
    sparse_rows_to_batch, string_col, updates_to_batch, validate_schema, validate_vector,
};
use super::sparse_index::{
    self, LoadedSparseIndex, Scope, SegmentEntry, SparseManifest, MANIFEST_VERSION,
};
use super::{
    to_store_error, IndexingConfig, BM25_TOKENS_COLUMN, DISTANCE_COLUMN, DISTANCE_TYPE,
    SCORE_COLUMN, SPARSE_INDICES_COLUMN, SPARSE_MODEL_COLUMN, SPARSE_VALUES_COLUMN, TABLE_NAME,
    VECTOR_COLUMN,
};
use crate::bm25::tokenizer::tokenize as bm25_tokenize;
use crate::error::{MinSyncError, Result};
use crate::sparse::inverted::{IndexBuilder, InvertedFile};
use crate::sparse::{SparseVector, TopK};
use crate::types::IndexState;
use crate::vectorstore::{
    Document, DocumentUpdate, Filter, QueryHit, SparseTarget, StoredChunk, StoredEmbedding,
};
use arrow_array::{Array, RecordBatch, RecordBatchIterator, RecordBatchReader};
use arrow_schema::Schema;
use futures::TryStreamExt;
use lancedb::index::scalar::FullTextSearchQuery;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use lancedb::table::{MergeResult, NewColumnTransform, OptimizeAction};
use lancedb::{Connection, Table};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

const RESCORE_CHUNK: usize = 512;
const INSERT_SUB_BATCH: usize = 1024;
const BM25_BACKFILL_BATCH: usize = 1024;
const BM25_META_FILE: &str = "bm25-fts-meta.json";
const MAX_BM25_POSTFILTER_OVERFETCH: usize = 65_536;

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct Bm25FtsMeta {
    language: String,
    single_source_id: Option<String>,
}

#[derive(Default)]
struct PendingSparseDelta {
    base_table_version: Option<(u64, u128)>,
    model: Option<String>,
    upserted: HashMap<String, SparseVector>,
    deleted: HashSet<String>,
    inserted_sources: HashSet<String>,
    dirty: bool,
    needs_full_reconcile: bool,
    table_started_empty: bool,
}

impl PendingSparseDelta {
    fn clear(&mut self) {
        self.base_table_version = None;
        self.model = None;
        self.upserted.clear();
        self.deleted.clear();
        self.inserted_sources.clear();
        self.dirty = false;
        self.needs_full_reconcile = false;
        self.table_started_empty = false;
    }

    fn reset_empty_session(&mut self) {
        self.base_table_version = None;
        self.model = None;
        self.upserted.clear();
        self.deleted.clear();
        self.inserted_sources.clear();
        self.dirty = false;
        self.needs_full_reconcile = false;
        self.table_started_empty = true;
    }
}

enum SimplifiedFilter {
    Everything,
    Nothing,
    Remaining(Filter),
}

fn simplify_source_filter(
    filter: Option<&Filter>,
    single_source_id: Option<&str>,
) -> SimplifiedFilter {
    let Some(filter) = filter else {
        return SimplifiedFilter::Everything;
    };
    let Some(expected) = single_source_id else {
        return SimplifiedFilter::Remaining(filter.clone());
    };
    match filter {
        Filter::Eq(field, value) if field == "source_id" => {
            if value == expected {
                SimplifiedFilter::Everything
            } else {
                SimplifiedFilter::Nothing
            }
        }
        Filter::And(nested) => {
            let mut kept = Vec::new();
            for item in nested {
                match simplify_source_filter(Some(item), Some(expected)) {
                    SimplifiedFilter::Nothing => return SimplifiedFilter::Nothing,
                    SimplifiedFilter::Everything => {}
                    SimplifiedFilter::Remaining(rem) => kept.push(rem),
                }
            }
            match kept.len() {
                0 => SimplifiedFilter::Everything,
                1 => SimplifiedFilter::Remaining(kept.pop().expect("single filter")),
                _ => SimplifiedFilter::Remaining(Filter::And(kept)),
            }
        }
        other => SimplifiedFilter::Remaining(other.clone()),
    }
}

pub(super) struct LanceDbInner {
    conn: Connection,
    table: Table,
    dim: usize,
    indexing: IndexingConfig,
    store_dir: PathBuf,
    read_only: bool,
    pending_sparse: PendingSparseDelta,
}

impl LanceDbInner {
    pub(super) async fn open(
        uri: &str,
        dim: usize,
        indexing: IndexingConfig,
        read_only: bool,
    ) -> Result<Self> {
        let conn = lancedb::connect(uri)
            .execute()
            .await
            .map_err(to_store_error)?;
        let table_names = conn.table_names().execute().await.map_err(to_store_error)?;
        let (table, table_started_empty) = if table_names.iter().any(|name| name == TABLE_NAME) {
            let table = conn
                .open_table(TABLE_NAME)
                .execute()
                .await
                .map_err(to_store_error)?;
            if Self::needs_legacy_migration(&table).await? {
                if read_only {
                    return Err(MinSyncError::VectorStore(
                        "index predates sparse retrieval — run `minsync sync` once to migrate"
                            .into(),
                    ));
                }
                Self::migrate(&table, &PathBuf::from(uri)).await?;
            } else if !read_only && Self::needs_bm25_migration(&table).await? {
                Self::migrate(&table, &PathBuf::from(uri)).await?;
            }
            validate_schema(&table.schema().await.map_err(to_store_error)?, dim)?;
            if !read_only {
                Self::upgrade_compression_metadata(&table).await?;
            }
            let empty = table.count_rows(None).await.map_err(to_store_error)? == 0;
            (table, empty)
        } else if read_only {
            return Err(MinSyncError::NeverSynced);
        } else {
            let table = conn
                .create_empty_table(TABLE_NAME, schema(dim)?)
                .execute()
                .await
                .map_err(to_store_error)?;
            (table, true)
        };

        let pending_sparse = PendingSparseDelta {
            table_started_empty,
            ..Default::default()
        };

        Ok(Self {
            conn,
            table,
            dim,
            indexing,
            store_dir: PathBuf::from(uri),
            read_only,
            pending_sparse,
        })
    }

    async fn needs_legacy_migration(table: &Table) -> Result<bool> {
        let schema = table.schema().await.map_err(to_store_error)?;
        Ok(schema.field_with_name("lexical_text").is_ok()
            || sparse_fields()
                .iter()
                .any(|field| schema.field_with_name(field.name()).is_err()))
    }

    async fn needs_bm25_migration(table: &Table) -> Result<bool> {
        let schema = table.schema().await.map_err(to_store_error)?;
        Ok(schema.field_with_name(BM25_TOKENS_COLUMN).is_err())
    }

    async fn upgrade_compression_metadata(table: &Table) -> Result<()> {
        let existing = table.schema().await.map_err(to_store_error)?;
        let updates = missing_compression_metadata_updates(&existing);
        if !updates.is_empty() {
            table
                .update_field_metadata(&updates)
                .await
                .map_err(to_store_error)?;
        }
        Ok(())
    }

    async fn migrate(table: &Table, store_dir: &std::path::Path) -> Result<()> {
        let indices = table.list_indices().await.map_err(to_store_error)?;
        for index in indices
            .iter()
            .filter(|index| index.columns.iter().any(|column| column == "lexical_text"))
        {
            table
                .drop_index(&index.name)
                .await
                .map_err(to_store_error)?;
        }
        let schema = table.schema().await.map_err(to_store_error)?;
        let mut missing: Vec<_> = sparse_fields()
            .into_iter()
            .filter(|field| schema.field_with_name(field.name()).is_err())
            .collect();
        let adding_bm25 = schema.field_with_name(BM25_TOKENS_COLUMN).is_err();
        if adding_bm25 {
            missing.push(bm25_tokens_field());
        }
        if !missing.is_empty() {
            table
                .add_columns()
                .transform(NewColumnTransform::AllNulls(Arc::new(Schema::new(missing))))
                .execute()
                .await
                .map_err(to_store_error)?;
        }
        if adding_bm25 {
            let _ = std::fs::remove_file(store_dir.join(BM25_META_FILE));
        }
        if schema.field_with_name("lexical_text").is_ok() {
            table
                .drop_columns(&["lexical_text"])
                .await
                .map_err(to_store_error)?;
        }
        Ok(())
    }

    fn bm25_tokens_language(&self) -> Option<&str> {
        self.indexing
            .bm25_inverted_index
            .then_some(self.indexing.bm25_language.as_str())
    }

    async fn record_sparse_base(&mut self) -> Result<()> {
        if self.pending_sparse.base_table_version.is_none() {
            self.pending_sparse.base_table_version = Some(self.table_identity().await?);
        }
        Ok(())
    }

    pub(super) async fn upsert(&mut self, docs: Vec<Document>) -> Result<()> {
        if docs.is_empty() {
            return Ok(());
        }
        self.record_sparse_base().await?;
        let bm25_lang = self.bm25_tokens_language().map(str::to_string);
        if bm25_lang.is_none() {
            self.remove_bm25_meta();
        } else {
            self.record_inserted_sources(&docs)?;
        }
        let docs = dedupe_documents(docs);
        let batch = docs_to_batch(&docs, self.dim, bm25_lang.as_deref())?;
        self.merge_by_id(batch, true).await?;
        self.pending_sparse.dirty = true;
        for doc in &docs {
            self.pending_sparse
                .inserted_sources
                .insert(doc.source_id.clone());
            self.pending_sparse.upserted.remove(&doc.id);
            self.pending_sparse.deleted.insert(doc.id.clone());
        }
        Ok(())
    }

    pub(super) async fn insert_new(&mut self, docs: Vec<Document>) -> Result<()> {
        if docs.is_empty() {
            return Ok(());
        }
        self.record_sparse_base().await?;
        let bm25_lang = self.bm25_tokens_language().map(str::to_string);
        if bm25_lang.is_none() {
            self.remove_bm25_meta();
        } else {
            self.record_inserted_sources(&docs)?;
        }
        let docs = dedupe_documents(docs);
        for doc in &docs {
            self.pending_sparse
                .inserted_sources
                .insert(doc.source_id.clone());
        }
        let batch_schema = schema(self.dim)?;
        let dim = self.dim;
        let mut iter = docs.into_iter();
        let batches = std::iter::from_fn(move || {
            let chunk: Vec<Document> = iter.by_ref().take(INSERT_SUB_BATCH).collect();
            if chunk.is_empty() {
                return None;
            }
            Some(
                docs_to_batch(&chunk, dim, bm25_lang.as_deref())
                    .map_err(|error| arrow_schema::ArrowError::ExternalError(Box::new(error))),
            )
        });
        let reader: Box<dyn RecordBatchReader + Send> =
            Box::new(RecordBatchIterator::new(batches, batch_schema));
        self.table
            .add(reader)
            .execute()
            .await
            .map_err(to_store_error)?;
        self.pending_sparse.dirty = true;
        Ok(())
    }

    pub(super) async fn insert_new_chunks(&mut self, chunks: Vec<StoredChunk>) -> Result<()> {
        if chunks.is_empty() {
            return Ok(());
        }
        self.record_sparse_base().await?;
        let bm25_lang = self.bm25_tokens_language().map(str::to_string);
        let chunks = dedupe_chunks(chunks);
        let source_ids: Vec<String> = chunks
            .iter()
            .map(|chunk| chunk.doc.source_id.clone())
            .collect();
        if bm25_lang.is_none() {
            self.remove_bm25_meta();
        } else {
            let docs_meta: Vec<&str> = source_ids.iter().map(String::as_str).collect();
            self.record_inserted_source_ids(&docs_meta)?;
        }
        let sparse_delta: Vec<(String, Option<(String, SparseVector)>)> = chunks
            .iter()
            .map(|chunk| (chunk.doc.id.clone(), chunk.sparse.clone()))
            .collect();
        let batch_schema = schema(self.dim)?;
        let dim = self.dim;
        let mut iter = chunks.into_iter();
        let batches = std::iter::from_fn(move || {
            let slice: Vec<StoredChunk> = iter.by_ref().take(INSERT_SUB_BATCH).collect();
            if slice.is_empty() {
                return None;
            }
            Some(
                chunks_to_batch(&slice, dim, bm25_lang.as_deref())
                    .map_err(|error| arrow_schema::ArrowError::ExternalError(Box::new(error))),
            )
        });
        let reader: Box<dyn RecordBatchReader + Send> =
            Box::new(RecordBatchIterator::new(batches, batch_schema));
        self.table
            .add(reader)
            .execute()
            .await
            .map_err(to_store_error)?;

        for source_id in source_ids {
            self.pending_sparse.inserted_sources.insert(source_id);
        }
        self.pending_sparse.dirty = true;
        for (id, sparse) in sparse_delta {
            match sparse {
                Some((model, vector)) => {
                    if self
                        .pending_sparse
                        .model
                        .as_deref()
                        .is_some_and(|prev| prev != model)
                    {
                        self.pending_sparse.needs_full_reconcile = true;
                        continue;
                    }
                    self.pending_sparse.model = Some(model);
                    if vector.is_empty() {
                        self.pending_sparse.upserted.remove(&id);
                        self.pending_sparse.deleted.insert(id);
                    } else {
                        self.pending_sparse.deleted.remove(&id);
                        self.pending_sparse.upserted.insert(id, vector);
                    }
                }
                None => {
                    self.pending_sparse.upserted.remove(&id);
                    self.pending_sparse.deleted.insert(id);
                }
            }
        }
        Ok(())
    }

    pub(super) async fn update(&mut self, updates: Vec<DocumentUpdate>) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        self.record_sparse_base().await?;
        let mut last: HashMap<&str, &DocumentUpdate> = HashMap::with_capacity(updates.len());
        for update in &updates {
            last.insert(update.id.as_str(), update);
        }
        let mut ordered: Vec<&DocumentUpdate> = last.into_values().collect();
        ordered.sort_by(|a, b| a.id.cmp(&b.id));
        let batch = updates_to_batch(&ordered)?;
        self.merge_by_id(batch, false).await?;
        Ok(())
    }

    async fn merge_by_id(&self, batch: RecordBatch, insert_new: bool) -> Result<MergeResult> {
        let batch_schema = batch.schema();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch_schema.clone());
        let mut merge = self.table.merge_insert(&["id"]);
        merge.when_matched_update_all(None);
        if insert_new {
            merge.when_not_matched_insert_all();
        }
        match merge.execute(Box::new(reader)).await {
            Ok(result) => Ok(result),
            Err(error) if error.to_string().contains("Missing too many rows in merge") => {
                self.table
                    .optimize(OptimizeAction::Compact {
                        options: compaction_options(self.indexing.compact_target_rows),
                        remap_options: None,
                    })
                    .await
                    .map_err(to_store_error)?;
                let retry_reader = RecordBatchIterator::new(vec![Ok(batch)], batch_schema);
                let mut retry = self.table.merge_insert(&["id"]);
                retry.when_matched_update_all(None);
                if insert_new {
                    retry.when_not_matched_insert_all();
                }
                retry
                    .execute(Box::new(retry_reader))
                    .await
                    .map_err(to_store_error)
            }
            Err(error) => Err(to_store_error(error)),
        }
    }

    pub(super) async fn fetch(&self, ids: Vec<String>) -> Result<Vec<Document>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let filter = id_in_filter(ids.iter().map(String::as_str));
        let mut docs = self.scan_documents(Some(filter)).await?;
        docs.sort_by_key(|doc| ids.iter().position(|id| *id == doc.id).unwrap_or(ids.len()));
        Ok(docs)
    }

    pub(super) async fn fetch_embeddings_by_content_hash(
        &self,
        hashes: Vec<String>,
    ) -> Result<HashMap<String, Vec<f32>>> {
        let mut found = HashMap::new();
        if hashes.is_empty() {
            return Ok(found);
        }
        let batches: Vec<RecordBatch> = self
            .table
            .query()
            .only_if(column_in_filter(
                "content_hash",
                hashes.iter().map(String::as_str),
            ))
            .select(Select::Columns(vec![
                "content_hash".to_string(),
                VECTOR_COLUMN.to_string(),
            ]))
            .execute()
            .await
            .map_err(to_store_error)?
            .try_collect()
            .await
            .map_err(to_store_error)?;
        for batch in batches {
            for (hash, vector) in batch_to_hash_embeddings(&batch)? {
                if vector.iter().all(|value| value.is_finite()) {
                    found.entry(hash).or_insert(vector);
                }
            }
        }
        Ok(found)
    }

    pub(super) async fn documents(&self) -> Result<Vec<Document>> {
        self.scan_documents(None).await
    }

    pub(super) async fn embeddings(&self) -> Result<Vec<StoredEmbedding>> {
        let batches: Vec<RecordBatch> = self
            .table
            .query()
            .select(Select::Columns(vec![
                "id".to_string(),
                "path".to_string(),
                "content_hash".to_string(),
                VECTOR_COLUMN.to_string(),
            ]))
            .execute()
            .await
            .map_err(to_store_error)?
            .try_collect()
            .await
            .map_err(to_store_error)?;
        let mut rows = Vec::new();
        for batch in batches {
            rows.extend(batch_to_stored_embeddings(&batch)?);
        }
        Ok(rows)
    }
    pub(super) async fn scan_chunks(
        &self,
        after: Option<String>,
        limit: usize,
    ) -> Result<Vec<StoredChunk>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut columns: Vec<String> = [
            "id",
            "text",
            "source_id",
            "path",
            "chunk_schema_id",
            "chunk_type",
            "heading_path",
            "content_hash",
            "seen_token",
            SPARSE_MODEL_COLUMN,
            SPARSE_INDICES_COLUMN,
            SPARSE_VALUES_COLUMN,
        ]
        .iter()
        .map(|name| name.to_string())
        .collect();
        columns.dedup();
        let mut query = self
            .table
            .query()
            .select(Select::Columns(columns))
            .order_by(Some(vec![lancedb::query::ColumnOrdering::asc_nulls_last(
                "id".to_string(),
            )]))
            .limit(limit);
        if let Some(after) = after {
            query = query.only_if(format!(
                "id > '{}'",
                super::filters::escape_sql_literal(&after)
            ));
        }
        let batches: Vec<RecordBatch> = query
            .execute()
            .await
            .map_err(to_store_error)?
            .try_collect()
            .await
            .map_err(to_store_error)?;
        let mut chunks = Vec::new();
        for batch in batches {
            chunks.extend(batch_to_stored_chunks(&batch)?);
        }
        Ok(chunks)
    }

    pub(super) async fn existing_ids(&self, ids: Vec<String>) -> Result<HashSet<String>> {
        if ids.is_empty() {
            return Ok(HashSet::new());
        }
        let mut found = HashSet::new();
        for chunk in ids.chunks(RESCORE_CHUNK) {
            let mut stream = self
                .table
                .query()
                .only_if(id_in_filter(chunk.iter().map(String::as_str)))
                .select(Select::Columns(vec!["id".to_string()]))
                .execute()
                .await
                .map_err(to_store_error)?;
            while let Some(batch) = stream.try_next().await.map_err(to_store_error)? {
                let column = string_col(&batch, "id")?;
                for row in 0..batch.num_rows() {
                    found.insert(column.value(row).to_string());
                }
            }
        }
        Ok(found)
    }

    async fn ids_matching_sql(&self, sql: &str) -> Result<Vec<String>> {
        let mut stream = self
            .table
            .query()
            .only_if(sql)
            .select(Select::Columns(vec!["id".to_string()]))
            .execute()
            .await
            .map_err(to_store_error)?;
        let mut ids = Vec::new();
        while let Some(batch) = stream.try_next().await.map_err(to_store_error)? {
            let column = string_col(&batch, "id")?;
            for row in 0..batch.num_rows() {
                ids.push(column.value(row).to_string());
            }
        }
        Ok(ids)
    }

    pub(super) async fn delete_by_filter(&mut self, filter: Filter) -> Result<usize> {
        let sql = filter_to_sql(&filter)?;
        let deleted_ids = self.ids_matching_sql(&sql).await?;
        if deleted_ids.is_empty() {
            return Ok(0);
        }
        self.record_sparse_base().await?;
        let result = self.table.delete(&sql).await.map_err(to_store_error)?;
        self.pending_sparse.dirty = true;
        for id in deleted_ids {
            self.pending_sparse.upserted.remove(&id);
            self.pending_sparse.deleted.insert(id);
        }
        usize::try_from(result.num_deleted_rows).map_err(to_store_error)
    }

    pub(super) async fn fragment_count(&self) -> Result<usize> {
        Ok(self
            .table
            .stats()
            .await
            .map_err(to_store_error)?
            .fragment_stats
            .num_fragments)
    }

    pub(super) async fn query(
        &self,
        vector: Vec<f32>,
        filter: Option<Filter>,
        topk: usize,
    ) -> Result<Vec<QueryHit>> {
        if topk == 0 {
            return Ok(Vec::new());
        }
        validate_vector(&vector, self.dim, "query vector")?;
        let sql_filter = filter.as_ref().map(filter_to_sql).transpose()?;

        let mut query = self
            .table
            .vector_search(vector)
            .map_err(to_store_error)?
            .column(VECTOR_COLUMN)
            .distance_type(DISTANCE_TYPE)
            .limit(topk)
            .select(Select::columns(&[
                "id",
                "path",
                "heading_path",
                "chunk_type",
                "text",
                "content_hash",
                DISTANCE_COLUMN,
            ]));
        if let Some(sql) = sql_filter {
            query = query.only_if(sql);
        }

        let batches: Vec<RecordBatch> = query
            .execute()
            .await
            .map_err(to_store_error)?
            .try_collect()
            .await
            .map_err(to_store_error)?;

        let mut hits = Vec::new();
        for batch in batches {
            hits.extend(batch_to_query_hits(&batch)?);
        }

        hits.sort_by(|left, right| {
            right
                .score
                .partial_cmp(&left.score)
                .unwrap_or(Ordering::Equal)
        });
        hits.truncate(topk);
        Ok(hits)
    }

    pub(super) async fn rows_missing_sparse(
        &self,
        model: String,
        scope: Option<Filter>,
        limit: usize,
    ) -> Result<Vec<SparseTarget>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut predicate = missing_sparse_filter(&model);
        if let Some(scope) = &scope {
            predicate = format!("({}) AND {predicate}", filter_to_sql(scope)?);
        }
        let batches: Vec<RecordBatch> = self
            .table
            .query()
            .only_if(predicate)
            .select(Select::columns(&["id", "path", "content_hash", "text"]))
            .limit(limit)
            .execute()
            .await
            .map_err(to_store_error)?
            .try_collect()
            .await
            .map_err(to_store_error)?;
        let mut targets = Vec::new();
        for batch in &batches {
            targets.extend(batch_to_sparse_targets(batch)?);
        }
        targets.truncate(limit);
        Ok(targets)
    }

    pub(super) async fn count_missing_sparse(&self, model: String) -> Result<usize> {
        self.table
            .count_rows(Some(missing_sparse_filter(&model)))
            .await
            .map_err(to_store_error)
    }

    pub(super) async fn set_sparse(
        &mut self,
        model: String,
        rows: Vec<(String, SparseVector)>,
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        self.record_sparse_base().await?;
        let mut last: HashMap<&str, &(String, SparseVector)> = HashMap::with_capacity(rows.len());
        for row in &rows {
            last.insert(row.0.as_str(), row);
        }
        let mut ordered: Vec<&(String, SparseVector)> = last.into_values().collect();
        ordered.sort_by(|a, b| a.0.cmp(&b.0));
        let batch = sparse_rows_to_batch(&model, &ordered)?;
        let merge_result = self.merge_by_id(batch, false).await?;
        let matched: Option<HashSet<String>> =
            if (merge_result.num_updated_rows as usize) < ordered.len() {
                let ids: Vec<String> = ordered.iter().map(|(id, _)| id.clone()).collect();
                Some(self.existing_ids(ids).await?)
            } else {
                None
            };
        if let Some(existing) = &matched {
            if existing.is_empty() {
                return Ok(());
            }
        }
        self.pending_sparse.dirty = true;
        if self
            .pending_sparse
            .model
            .as_deref()
            .is_some_and(|prev| prev != model)
        {
            self.pending_sparse.needs_full_reconcile = true;
            return Ok(());
        }
        self.pending_sparse.model = Some(model);
        for &(id, vector) in &ordered {
            if matched
                .as_ref()
                .is_some_and(|existing| !existing.contains(id))
            {
                continue;
            }
            if vector.is_empty() {
                self.pending_sparse.upserted.remove(id);
                self.pending_sparse.deleted.insert(id.clone());
            } else {
                self.pending_sparse.deleted.remove(id);
                self.pending_sparse
                    .upserted
                    .insert(id.clone(), vector.clone());
            }
        }
        Ok(())
    }

    pub(super) async fn fetch_sparse_by_content_hash(
        &self,
        model: String,
        hashes: Vec<String>,
    ) -> Result<HashMap<String, SparseVector>> {
        let mut found = HashMap::new();
        if hashes.is_empty() {
            return Ok(found);
        }
        let predicate = format!(
            "{} AND {}",
            column_in_filter("content_hash", hashes.iter().map(String::as_str)),
            has_sparse_filter(&model)
        );
        let batches: Vec<RecordBatch> = self
            .table
            .query()
            .only_if(predicate)
            .select(Select::columns(&[
                "content_hash",
                SPARSE_INDICES_COLUMN,
                SPARSE_VALUES_COLUMN,
            ]))
            .execute()
            .await
            .map_err(to_store_error)?
            .try_collect()
            .await
            .map_err(to_store_error)?;
        for batch in &batches {
            for (hash, vector) in batch_to_hash_sparse(batch)? {
                found.entry(hash).or_insert(vector);
            }
        }
        Ok(found)
    }

    pub(super) async fn query_sparse(
        &self,
        model: String,
        vector: SparseVector,
        filter: Option<Filter>,
        topk: usize,
    ) -> Result<Vec<QueryHit>> {
        if topk == 0 || vector.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(hits) = self
            .query_sparse_from_index(&model, &vector, filter.as_ref(), topk)
            .await?
        {
            return Ok(hits);
        }
        let ranked = self
            .ranked_by_scan(&model, &vector, filter.as_ref(), topk)
            .await?;
        self.fetch_scored_hits(&model, &ranked, None).await
    }

    async fn fetch_scored_hits(
        &self,
        model: &str,
        ranked: &[(f32, String)],
        extra_sql_filter: Option<&str>,
    ) -> Result<Vec<QueryHit>> {
        if ranked.is_empty() {
            return Ok(Vec::new());
        }
        let scored: HashMap<String, f32> = ranked
            .iter()
            .map(|(score, id)| (id.clone(), *score))
            .collect();
        let mut by_id: HashMap<String, QueryHit> = HashMap::with_capacity(ranked.len());
        for chunk in ranked.chunks(RESCORE_CHUNK) {
            let mut predicate = format!(
                "({}) AND {}",
                id_in_filter(chunk.iter().map(|(_, id)| id.as_str())),
                has_sparse_filter(model)
            );
            if let Some(extra) = extra_sql_filter {
                predicate = format!("{predicate} AND ({extra})");
            }
            let batches: Vec<RecordBatch> = self
                .table
                .query()
                .only_if(predicate)
                .select(Select::columns(&[
                    "id",
                    "path",
                    "heading_path",
                    "chunk_type",
                    "text",
                    "content_hash",
                ]))
                .execute()
                .await
                .map_err(to_store_error)?
                .try_collect()
                .await
                .map_err(to_store_error)?;
            for batch in &batches {
                for hit in batch_to_scored_hits(batch, &scored)? {
                    by_id.insert(hit.doc_id.clone(), hit);
                }
            }
        }
        Ok(ranked
            .iter()
            .filter_map(|(_, id)| by_id.remove(id))
            .collect())
    }

    pub(super) async fn query_bm25(
        &self,
        query: String,
        language: String,
        filter: Option<Filter>,
        topk: usize,
    ) -> Result<Vec<QueryHit>> {
        if topk == 0 || !self.indexing.bm25_inverted_index {
            return Ok(Vec::new());
        }
        let query_tokens = bm25_tokenize(&query, &language)?;
        if query_tokens.is_empty() {
            return Ok(Vec::new());
        }
        let Some(meta) = self.read_bm25_meta() else {
            return Ok(Vec::new());
        };
        if meta.language != language {
            return Ok(Vec::new());
        }
        let Some(info) = bm25_fts_info(&self.table).await? else {
            return Ok(Vec::new());
        };
        if info.indexed_rows == 0 {
            return Ok(Vec::new());
        }
        let effective_filter =
            match simplify_source_filter(filter.as_ref(), meta.single_source_id.as_deref()) {
                SimplifiedFilter::Nothing => return Ok(Vec::new()),
                SimplifiedFilter::Everything => None,
                SimplifiedFilter::Remaining(rem) => Some(rem),
            };
        let query_str = query_tokens.join(" ");
        match effective_filter {
            None => {
                self.execute_bm25_fts(&query_str, None, topk, None, false)
                    .await
            }
            Some(rem) if info.segments <= 1 => {
                let sql = filter_to_sql(&rem)?;
                self.execute_bm25_fts(&query_str, Some(&sql), topk, None, false)
                    .await
            }
            Some(rem) => {
                let sql = filter_to_sql(&rem)?;
                let cap = info
                    .indexed_rows
                    .min(MAX_BM25_POSTFILTER_OVERFETCH)
                    .max(topk);
                let mut fetch = topk.saturating_mul(16).max(512).min(cap);
                loop {
                    let hits = self
                        .execute_bm25_fts(&query_str, Some(&sql), topk, Some(fetch), true)
                        .await?;
                    if hits.len() >= topk || fetch >= cap {
                        return Ok(hits);
                    }
                    fetch = fetch.saturating_mul(8).min(cap);
                }
            }
        }
    }

    async fn execute_bm25_fts(
        &self,
        query_str: &str,
        sql_filter: Option<&str>,
        topk: usize,
        fts_limit: Option<usize>,
        postfilter: bool,
    ) -> Result<Vec<QueryHit>> {
        let mut fts = FullTextSearchQuery::new(query_str.to_string())
            .with_column(BM25_TOKENS_COLUMN.to_string())
            .map_err(to_store_error)?;
        if let Some(limit) = fts_limit {
            fts = fts.limit(Some(limit as i64));
        }
        let mut query = self
            .table
            .query()
            .full_text_search(fts)
            .fast_search()
            .select(Select::columns(&[
                "id",
                "path",
                "heading_path",
                "chunk_type",
                "text",
                "content_hash",
                SCORE_COLUMN,
            ]))
            .limit(topk);
        if postfilter {
            query = query.postfilter();
        }
        if let Some(sql) = sql_filter {
            query = query.only_if(sql);
        }
        let batches: Vec<RecordBatch> = query
            .execute()
            .await
            .map_err(to_store_error)?
            .try_collect()
            .await
            .map_err(to_store_error)?;
        let mut hits = Vec::new();
        for batch in &batches {
            hits.extend(batch_to_fts_hits(batch)?);
        }
        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        hits.truncate(topk);
        Ok(hits)
    }

    fn bm25_meta_path(&self) -> PathBuf {
        self.store_dir.join(BM25_META_FILE)
    }

    fn read_bm25_meta(&self) -> Option<Bm25FtsMeta> {
        let content = std::fs::read_to_string(self.bm25_meta_path()).ok()?;
        serde_json::from_str(&content).ok()
    }

    fn write_bm25_meta(&self, meta: &Bm25FtsMeta) -> Result<()> {
        let path = self.bm25_meta_path();
        let bytes = serde_json::to_vec(meta).map_err(to_store_error)?;
        let tmp = self
            .store_dir
            .join(format!(".{BM25_META_FILE}-{}.tmp", std::process::id()));
        std::fs::write(&tmp, &bytes).map_err(to_store_error)?;
        if std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::remove_file(&tmp);
            std::fs::write(&path, &bytes).map_err(to_store_error)?;
        }
        Ok(())
    }

    fn remove_bm25_meta(&self) {
        let _ = std::fs::remove_file(self.bm25_meta_path());
    }

    fn record_inserted_sources(&self, docs: &[Document]) -> Result<()> {
        let source_ids: Vec<&str> = docs.iter().map(|doc| doc.source_id.as_str()).collect();
        self.record_inserted_source_ids(&source_ids)
    }

    fn record_inserted_source_ids(&self, source_ids: &[&str]) -> Result<()> {
        let Some(mut meta) = self.read_bm25_meta() else {
            return Ok(());
        };
        let Some(expected) = meta.single_source_id.as_deref() else {
            return Ok(());
        };
        if source_ids.iter().any(|source_id| *source_id != expected) {
            meta.single_source_id = None;
            self.write_bm25_meta(&meta)?;
        }
        Ok(())
    }

    async fn detect_single_source_id(&self) -> Result<Option<String>> {
        let mut stream = self
            .table
            .query()
            .select(Select::columns(&["source_id"]))
            .limit(1)
            .execute()
            .await
            .map_err(to_store_error)?;
        let mut first: Option<String> = None;
        while let Some(batch) = stream.try_next().await.map_err(to_store_error)? {
            if batch.num_rows() > 0 {
                let col = string_col(&batch, "source_id")?;
                first = Some(col.value(0).to_string());
                break;
            }
        }
        let Some(source_id) = first else {
            return Ok(None);
        };
        let others = self
            .table
            .count_rows(Some(format!(
                "source_id != '{}'",
                super::filters::escape_sql_literal(&source_id)
            )))
            .await
            .map_err(to_store_error)?;
        if others == 0 {
            Ok(Some(source_id))
        } else {
            Ok(None)
        }
    }

    async fn backfill_bm25_tokens(&self, language: &str, only_missing: bool) -> Result<usize> {
        let mut query = self.table.query().select(Select::columns(&["id", "text"]));
        if only_missing {
            query = query.only_if(format!("{BM25_TOKENS_COLUMN} IS NULL"));
        }
        let mut stream = query.execute().await.map_err(to_store_error)?;
        let mut updated = 0usize;
        let mut pending: Vec<(String, String)> = Vec::with_capacity(BM25_BACKFILL_BATCH);
        while let Some(batch) = stream.try_next().await.map_err(to_store_error)? {
            let ids = string_col(&batch, "id")?;
            let texts = string_col(&batch, "text")?;
            for row in 0..batch.num_rows() {
                let tokens = bm25_tokenize(texts.value(row), language)?;
                pending.push((ids.value(row).to_string(), tokens.join(" ")));
                if pending.len() >= BM25_BACKFILL_BATCH {
                    let merge_batch = bm25_tokens_to_batch(&pending)?;
                    self.merge_by_id(merge_batch, false).await?;
                    updated += pending.len();
                    pending.clear();
                }
            }
        }
        if !pending.is_empty() {
            let merge_batch = bm25_tokens_to_batch(&pending)?;
            self.merge_by_id(merge_batch, false).await?;
            updated += pending.len();
        }
        Ok(updated)
    }

    async fn maintain_bm25_index(&self, min_unindexed: usize, force_merge: bool) -> Result<()> {
        if self.read_only {
            return Ok(());
        }
        bm25_index::cleanup_interrupted_builds(&self.store_dir)?;
        bm25_index::remove(&self.store_dir)?;
        if !self.indexing.bm25_inverted_index {
            drop_bm25_fts_index(&self.table).await?;
            self.remove_bm25_meta();
            return Ok(());
        }
        let language = self.indexing.bm25_language.as_str();
        crate::bm25::tokenizer::validate_language(language)?;
        let stored_meta = self.read_bm25_meta();
        let single_source_id = match stored_meta.as_ref() {
            Some(prev) if prev.language == language => prev.single_source_id.clone(),
            Some(_) => {
                self.backfill_bm25_tokens(language, false).await?;
                drop_bm25_fts_index(&self.table).await?;
                self.detect_single_source_id().await?
            }
            None => {
                self.backfill_bm25_tokens(language, true).await?;
                self.detect_single_source_id().await?
            }
        };
        let built = maintain_bm25_fts_index(
            &self.table,
            self.indexing.bm25_index_min_rows,
            min_unindexed,
            force_merge,
        )
        .await?;
        if built {
            let next_meta = Bm25FtsMeta {
                language: language.to_string(),
                single_source_id,
            };
            if stored_meta.as_ref() != Some(&next_meta) {
                self.write_bm25_meta(&next_meta)?;
            }
        } else {
            self.remove_bm25_meta();
        }
        Ok(())
    }

    async fn ranked_by_scan(
        &self,
        model: &str,
        vector: &SparseVector,
        filter: Option<&Filter>,
        topk: usize,
    ) -> Result<Vec<(f32, String)>> {
        let mut predicate = has_sparse_filter(model);
        if let Some(filter) = filter {
            predicate = format!("({}) AND {predicate}", filter_to_sql(filter)?);
        }
        let mut stream = self
            .table
            .query()
            .only_if(predicate)
            .select(Select::columns(&[
                "id",
                SPARSE_INDICES_COLUMN,
                SPARSE_VALUES_COLUMN,
            ]))
            .execute()
            .await
            .map_err(to_store_error)?;
        let mut top = TopK::new(topk);
        while let Some(batch) = stream.try_next().await.map_err(to_store_error)? {
            score_sparse_batch(&batch, vector, &mut top)?;
        }
        Ok(top.into_sorted())
    }

    async fn table_identity(&self) -> Result<(u64, u128)> {
        let native = self
            .table
            .as_native()
            .ok_or_else(|| MinSyncError::VectorStore("the table is not a native table".into()))?;
        let manifest = native.manifest().await.map_err(to_store_error)?;
        Ok((manifest.version, manifest.timestamp_nanos))
    }

    async fn query_sparse_from_index(
        &self,
        model: &str,
        vector: &SparseVector,
        filter: Option<&Filter>,
        topk: usize,
    ) -> Result<Option<Vec<QueryHit>>> {
        if !self.indexing.sparse_inverted_index {
            return Ok(None);
        }
        let Some(loaded) = sparse_index::open(&self.store_dir) else {
            return Ok(None);
        };
        if loaded.manifest.model != model {
            return Ok(None);
        }
        let (version, timestamp) = self.table_identity().await?;
        let (overlay_upserted, overlay_deleted, is_lagging_snapshot) =
            if loaded.manifest.matches_table(version, timestamp) && !self.pending_sparse.dirty {
                (None, None, false)
            } else if !self.pending_sparse.needs_full_reconcile
                && self.pending_sparse.dirty
                && self.pending_sparse.base_table_version
                    == Some((
                        loaded.manifest.table_version,
                        loaded.manifest.table_timestamp_nanos,
                    ))
                && self
                    .pending_sparse
                    .model
                    .as_deref()
                    .is_none_or(|m| m == model)
            {
                (
                    Some(&self.pending_sparse.upserted),
                    Some(&self.pending_sparse.deleted),
                    false,
                )
            } else if !self.pending_sparse.dirty && loaded.manifest.table_version < version {
                (None, None, true)
            } else {
                return Ok(None);
            };

        let single_source_id = if overlay_upserted.is_some() {
            loaded.manifest.single_source_id.as_deref().filter(|src| {
                self.pending_sparse
                    .inserted_sources
                    .iter()
                    .all(|inserted| inserted == src)
            })
        } else {
            loaded.manifest.single_source_id.as_deref()
        };

        match sparse_index::scope(filter, single_source_id) {
            Scope::Nothing => Ok(Some(Vec::new())),
            Scope::Everything => {
                if !is_lagging_snapshot {
                    let ranked =
                        match loaded.score_topk(vector, overlay_upserted, overlay_deleted, topk) {
                            Ok(ranked) => ranked,
                            Err(error) => {
                                tracing::warn!(
                                    "sparse inverted index failed, scanning instead: {error}"
                                );
                                return Ok(None);
                            }
                        };
                    return self.fetch_scored_hits(model, &ranked, None).await.map(Some);
                }
                let mut ranked = match loaded.score_ranked_lazy(vector, None) {
                    Ok(ranked) => ranked,
                    Err(error) => {
                        tracing::warn!("sparse inverted index failed, scanning instead: {error}");
                        return Ok(None);
                    }
                };
                self.fetch_filtered_ranked_hits_lazy(
                    model,
                    &loaded,
                    &mut ranked,
                    None,
                    None,
                    None,
                    topk,
                )
                .await
                .map(Some)
            }
            Scope::Unknown => {
                let sql = filter.map(filter_to_sql).transpose()?;
                let mut ranked = match loaded.score_ranked_lazy(vector, overlay_upserted) {
                    Ok(ranked) => ranked,
                    Err(error) => {
                        tracing::warn!("sparse inverted index failed, scanning instead: {error}");
                        return Ok(None);
                    }
                };
                self.fetch_filtered_ranked_hits_lazy(
                    model,
                    &loaded,
                    &mut ranked,
                    overlay_upserted,
                    overlay_deleted,
                    sql.as_deref(),
                    topk,
                )
                .await
                .map(Some)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn fetch_filtered_ranked_hits_lazy(
        &self,
        model: &str,
        loaded: &sparse_index::LoadedSparseIndex,
        ranked: &mut sparse_index::LazyRankedSparse,
        overlay_upserted: Option<&HashMap<String, SparseVector>>,
        overlay_deleted: Option<&HashSet<String>>,
        sql_filter: Option<&str>,
        topk: usize,
    ) -> Result<Vec<QueryHit>> {
        if ranked.is_empty() || topk == 0 {
            return Ok(Vec::new());
        }
        let mut collected = Vec::with_capacity(topk.min(ranked.remaining()));
        let mut chunk_size = topk.saturating_mul(4).clamp(64, RESCORE_CHUNK);
        while ranked.remaining() > 0 && collected.len() < topk {
            let slice =
                ranked.resolve_next_chunk(loaded, overlay_upserted, overlay_deleted, chunk_size)?;
            if slice.is_empty() {
                break;
            }
            let hits = self.fetch_scored_hits(model, &slice, sql_filter).await?;
            collected.extend(hits);
            chunk_size = chunk_size.saturating_mul(2).min(RESCORE_CHUNK);
        }
        collected.truncate(topk);
        Ok(collected)
    }

    async fn rebuild_sparse_index_from_table(&mut self) -> Result<bool> {
        let Some((model, single_source_id)) = self.detect_sparse_model_and_source().await? else {
            sparse_index::remove(&self.store_dir)?;
            self.pending_sparse.clear();
            return Ok(false);
        };
        let predicate = has_sparse_filter(&model);
        let rows = self
            .table
            .count_rows(Some(predicate.clone()))
            .await
            .map_err(to_store_error)?;
        if rows < self.indexing.sparse_index_min_rows {
            sparse_index::remove(&self.store_dir)?;
            self.pending_sparse.clear();
            return Ok(false);
        }
        let complete = self
            .table
            .count_rows(Some(missing_sparse_filter(&model)))
            .await
            .map_err(to_store_error)?
            == 0;
        let (version, timestamp) = self.table_identity().await?;
        let dir = sparse_index::index_dir(&self.store_dir);
        std::fs::create_dir_all(&dir)?;
        let seg_id = 1u64;
        let file = sparse_index::segment_file_name(seg_id);
        let seg_path = dir.join(&file);
        let mut builder = IndexBuilder::new(
            &seg_path,
            &model,
            version,
            timestamp,
            self.indexing.sparse_index_memory_postings,
        )?;
        let columns = [
            "id",
            "source_id",
            SPARSE_INDICES_COLUMN,
            SPARSE_VALUES_COLUMN,
        ];
        let mut stream = self
            .table
            .query()
            .only_if(predicate.clone())
            .select(Select::columns(&columns))
            .execute()
            .await
            .map_err(to_store_error)?;
        while let Some(batch) = stream.try_next().await.map_err(to_store_error)? {
            count_sparse_batch(&batch, &mut builder)?;
        }
        for _ in 0..builder.plan()? {
            let mut stream = self
                .table
                .query()
                .only_if(predicate.clone())
                .select(Select::columns(&columns))
                .execute()
                .await
                .map_err(to_store_error)?;
            while let Some(batch) = stream.try_next().await.map_err(to_store_error)? {
                add_sparse_batch(&batch, &mut builder)?;
            }
            builder.end_pass()?;
        }
        let Some(stats) = builder.finish()? else {
            sparse_index::remove(&self.store_dir)?;
            self.pending_sparse.clear();
            return Ok(false);
        };
        if stats.rows < self.indexing.sparse_index_min_rows {
            sparse_index::remove(&self.store_dir)?;
            self.pending_sparse.clear();
            return Ok(false);
        }
        let _ = InvertedFile::open(&seg_path)?;
        let manifest = SparseManifest {
            version: MANIFEST_VERSION,
            model,
            single_source_id,
            next_segment_id: seg_id + 1,
            segments: vec![SegmentEntry {
                id: seg_id,
                file,
                rows: stats.rows,
                postings: stats.postings,
                dead_slots: Vec::new(),
            }],
            table_version: version,
            table_timestamp_nanos: timestamp,
            complete,
        };
        sparse_index::commit_manifest(&self.store_dir, &manifest)?;
        sparse_index::cleanup_orphans(&self.store_dir, Some(&manifest))?;
        self.pending_sparse.clear();
        Ok(true)
    }

    async fn detect_sparse_model_and_source(&self) -> Result<Option<(String, Option<String>)>> {
        let mut stream = self
            .table
            .query()
            .only_if("sparse_model IS NOT NULL")
            .select(Select::columns(&[SPARSE_MODEL_COLUMN]))
            .limit(1)
            .execute()
            .await
            .map_err(to_store_error)?;
        let mut model: Option<String> = None;
        while let Some(batch) = stream.try_next().await.map_err(to_store_error)? {
            let models = string_col(&batch, SPARSE_MODEL_COLUMN)?;
            for row in 0..batch.num_rows() {
                if !models.is_null(row) {
                    model = Some(models.value(row).to_string());
                    break;
                }
            }
            if model.is_some() {
                break;
            }
        }
        let Some(model) = model else {
            return Ok(None);
        };
        let other_models = self
            .table
            .count_rows(Some(format!(
                "sparse_model IS NOT NULL AND sparse_model <> '{}'",
                super::filters::escape_sql_literal(&model)
            )))
            .await
            .map_err(to_store_error)?;
        if other_models > 0 {
            return Ok(None);
        }
        let single_source_id = self.detect_single_source_id().await?;
        Ok(Some((model, single_source_id)))
    }

    async fn compact_with_aligned_indexes(&self) -> Result<bool> {
        if !needs_compaction(&self.table, self.indexing.compact_fragment_threshold).await? {
            return Ok(false);
        }
        maintain_scalar_indexes(&self.table, 1).await?;
        self.maintain_bm25_index(1, true).await?;
        compact_if_fragmented(
            &self.table,
            self.indexing.compact_fragment_threshold,
            self.indexing.compact_target_rows,
        )
        .await
    }

    pub(super) async fn flush(&mut self) -> Result<()> {
        self.record_sparse_base().await?;
        let compacted = self.compact_with_aligned_indexes().await?;
        if !compacted {
            maintain_scalar_indexes(&self.table, 1).await?;
            self.maintain_bm25_index(1, false).await?;
        }
        maintain_index(&self.table, &self.indexing).await?;
        self.prune_with(chrono::Duration::seconds(60), true).await?;
        self.maintain_sparse_index(false).await
    }

    pub(super) async fn optimize(&mut self) -> Result<()> {
        self.record_sparse_base().await?;
        maintain_scalar_indexes(&self.table, 1).await?;
        self.maintain_bm25_index(1, true).await?;
        self.table
            .optimize(OptimizeAction::Compact {
                options: compaction_options(self.indexing.compact_target_rows),
                remap_options: None,
            })
            .await
            .map_err(to_store_error)?;
        maintain_scalar_indexes(&self.table, 1).await?;
        maintain_index_for_optimize(&self.table, &self.indexing).await?;
        self.maintain_bm25_index(1, true).await?;
        self.prune_with(chrono::Duration::zero(), true).await?;
        self.maintain_sparse_index(true).await
    }

    async fn maintain_sparse_index(&mut self, force_compact: bool) -> Result<()> {
        if self.read_only {
            return Ok(());
        }
        sparse_index::cleanup_interrupted_builds(&self.store_dir)?;
        if !self.indexing.sparse_inverted_index {
            sparse_index::remove(&self.store_dir)?;
            self.pending_sparse.clear();
            return Ok(());
        }
        let (current_version, current_timestamp) = self.table_identity().await?;
        if let Some(mut loaded) = sparse_index::open(&self.store_dir) {
            let base_matches = self.pending_sparse.base_table_version.map_or_else(
                || {
                    loaded
                        .manifest
                        .matches_table(current_version, current_timestamp)
                },
                |(v, ts)| loaded.manifest.matches_table(v, ts),
            );
            let model_matches = self
                .pending_sparse
                .model
                .as_deref()
                .is_none_or(|m| m == loaded.manifest.model);
            if !self.pending_sparse.needs_full_reconcile && base_matches && model_matches {
                let complete = self
                    .table
                    .count_rows(Some(missing_sparse_filter(&loaded.manifest.model)))
                    .await
                    .map_err(to_store_error)?
                    == 0;
                if !self.pending_sparse.dirty && !loaded.manifest.should_compact(force_compact) {
                    if !loaded
                        .manifest
                        .matches_table(current_version, current_timestamp)
                        || loaded.manifest.complete != complete
                    {
                        loaded.manifest.table_version = current_version;
                        loaded.manifest.table_timestamp_nanos = current_timestamp;
                        loaded.manifest.complete = complete;
                        sparse_index::commit_manifest(&self.store_dir, &loaded.manifest)?;
                    }
                    self.pending_sparse.clear();
                    return Ok(());
                }
                sparse_index::apply_delta(
                    &self.store_dir,
                    loaded,
                    &self.pending_sparse.upserted,
                    &self.pending_sparse.deleted,
                    &self.pending_sparse.inserted_sources,
                    current_version,
                    current_timestamp,
                    complete,
                    self.indexing.sparse_index_memory_postings,
                    self.indexing.sparse_index_min_rows,
                    force_compact,
                )?;
                self.pending_sparse.clear();
                return Ok(());
            }
        } else if self.pending_sparse.table_started_empty
            && !self.pending_sparse.needs_full_reconcile
        {
            if self.pending_sparse.upserted.is_empty() {
                self.pending_sparse.reset_empty_session();
                return Ok(());
            }
            if self.pending_sparse.upserted.len() < self.indexing.sparse_index_min_rows {
                self.pending_sparse.clear();
                return Ok(());
            }
            if let Some(model) = self.pending_sparse.model.clone() {
                let single_source_id = if self.pending_sparse.inserted_sources.len() == 1 {
                    self.pending_sparse.inserted_sources.iter().next().cloned()
                } else if self.pending_sparse.inserted_sources.len() > 1 {
                    None
                } else {
                    self.detect_single_source_id().await?
                };
                let complete = self
                    .table
                    .count_rows(Some(missing_sparse_filter(&model)))
                    .await
                    .map_err(to_store_error)?
                    == 0;
                let empty_loaded = LoadedSparseIndex {
                    manifest: SparseManifest {
                        version: MANIFEST_VERSION,
                        model,
                        single_source_id,
                        next_segment_id: 1,
                        segments: Vec::new(),
                        table_version: current_version,
                        table_timestamp_nanos: current_timestamp,
                        complete,
                    },
                    segments: Vec::new(),
                };
                sparse_index::apply_delta(
                    &self.store_dir,
                    empty_loaded,
                    &self.pending_sparse.upserted,
                    &self.pending_sparse.deleted,
                    &self.pending_sparse.inserted_sources,
                    current_version,
                    current_timestamp,
                    complete,
                    self.indexing.sparse_index_memory_postings,
                    self.indexing.sparse_index_min_rows,
                    force_compact,
                )?;
                self.pending_sparse.clear();
                return Ok(());
            }
        }
        self.rebuild_sparse_index_from_table().await.map(|_| ())
    }

    pub(super) async fn checkpoint(&mut self) -> Result<()> {
        self.record_sparse_base().await?;
        let compacted = self.compact_with_aligned_indexes().await?;
        if !compacted {
            maintain_scalar_indexes(&self.table, DEFAULT_CHECKPOINT_SCALAR_UNINDEXED_THRESHOLD)
                .await?;
            self.maintain_bm25_index(DEFAULT_CHECKPOINT_BM25_UNINDEXED_THRESHOLD, false)
                .await?;
        }
        self.prune_with(chrono::Duration::minutes(10), true).await?;
        self.maintain_sparse_index(false).await
    }

    async fn prune_with(
        &self,
        older_than: chrono::Duration,
        delete_unverified: bool,
    ) -> Result<()> {
        self.table
            .optimize(OptimizeAction::Prune {
                older_than: Some(older_than),
                delete_unverified: Some(delete_unverified),
                error_if_tagged_old_versions: None,
            })
            .await
            .map_err(to_store_error)?;
        Ok(())
    }

    pub(super) async fn index_names(&self) -> Result<Vec<String>> {
        Ok(self
            .table
            .list_indices()
            .await
            .map_err(to_store_error)?
            .into_iter()
            .map(|index| index.name)
            .collect())
    }

    pub(super) async fn index_state(&self) -> Result<IndexState> {
        let indices = self.table.list_indices().await.map_err(to_store_error)?;
        let ann = indices
            .iter()
            .find(|index| index.columns.iter().any(|column| column == VECTOR_COLUMN));
        let unindexed_rows = match ann {
            Some(index) => self
                .table
                .index_stats(&index.name)
                .await
                .map_err(to_store_error)?
                .map(|stats| stats.num_unindexed_rows),
            None => None,
        };
        Ok(IndexState {
            ann_indexed: ann.is_some(),
            unindexed_rows,
            sparse_indexed: self.sparse_index_ready().await?,
            bm25_indexed: self.bm25_index_ready().await?,
        })
    }

    pub(super) async fn sparse_index_ready(&self) -> Result<bool> {
        if !self.indexing.sparse_inverted_index {
            return Ok(false);
        }
        let Some(loaded) = sparse_index::open(&self.store_dir) else {
            return Ok(false);
        };
        let (version, timestamp) = self.table_identity().await?;
        Ok(loaded.manifest.complete && loaded.manifest.matches_table(version, timestamp))
    }

    pub(super) async fn bm25_index_ready(&self) -> Result<bool> {
        if !self.indexing.bm25_inverted_index {
            return Ok(false);
        }
        if self.read_bm25_meta().map(|m| m.language).as_deref()
            != Some(self.indexing.bm25_language.as_str())
        {
            return Ok(false);
        }
        bm25_fts_index_ready(&self.table).await
    }

    pub(super) async fn doc_count(&self) -> Result<usize> {
        let _ = self.conn.uri();
        self.table.count_rows(None).await.map_err(to_store_error)
    }

    pub(super) async fn all_paths(&self) -> Result<Vec<String>> {
        let mut paths: Vec<_> = self
            .scan_paths()
            .await?
            .into_iter()
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        paths.sort();
        Ok(paths)
    }

    async fn scan_documents(&self, filter: Option<String>) -> Result<Vec<Document>> {
        let mut query = self.table.query();
        if let Some(filter) = filter {
            query = query.only_if(filter);
        }
        let batches: Vec<RecordBatch> = query
            .execute()
            .await
            .map_err(to_store_error)?
            .try_collect()
            .await
            .map_err(to_store_error)?;

        let mut docs = Vec::new();
        for batch in batches {
            docs.extend(batch_to_documents(&batch)?);
        }
        Ok(docs)
    }

    async fn scan_paths(&self) -> Result<Vec<String>> {
        let batches: Vec<RecordBatch> = self
            .table
            .query()
            .select(Select::Columns(vec!["path".to_string()]))
            .execute()
            .await
            .map_err(to_store_error)?
            .try_collect()
            .await
            .map_err(to_store_error)?;

        let mut paths = Vec::new();
        for batch in batches {
            let path_col = string_col(&batch, "path")?;
            for row in 0..batch.num_rows() {
                paths.push(path_col.value(row).to_string());
            }
        }
        Ok(paths)
    }
}

#[cfg(test)]
mod sparse_path_tests {
    use super::*;

    #[tokio::test]
    async fn selective_and_broad_queries_both_answer_from_lsm_sparse_index_with_overlay() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = LanceDbInner::open(
            dir.path().to_str().unwrap(),
            1,
            IndexingConfig {
                build_ann_index: false,
                sparse_index_min_rows: 1,
                ..IndexingConfig::default()
            },
            false,
        )
        .await
        .unwrap();
        let docs: Vec<_> = (0..128)
            .map(|i| Document {
                id: format!("d{i:03}"),
                embedding: vec![0.0],
                text: format!("document {i}"),
                source_id: "s".into(),
                path: format!("{i}.txt"),
                chunk_schema_id: "schema".into(),
                chunk_type: "text".into(),
                heading_path: String::new(),
                content_hash: format!("h{i}"),
                seen_token: "t".into(),
            })
            .collect();
        let rows = docs
            .iter()
            .enumerate()
            .map(|(i, doc)| {
                (
                    doc.id.clone(),
                    SparseVector::from_pairs([(0, 1.0), (i as u32 + 1, 2.0)]),
                )
            })
            .collect();
        store.insert_new(docs).await.unwrap();
        store.set_sparse("m".into(), rows).await.unwrap();
        store.flush().await.unwrap();
        let query = SparseVector::from_pairs([(43, 1.5)]);
        let indexed = store
            .query_sparse_from_index("m", &query, None, 1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(indexed.len(), 1);
        assert_eq!(indexed[0].doc_id, "d042");
        assert_eq!(indexed[0].score, 3.0);

        let broad = SparseVector::from_pairs([(0, 1.0)]);
        let broad_indexed = store
            .query_sparse_from_index("m", &broad, None, 1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(broad_indexed.len(), 1);
        assert_eq!(broad_indexed[0].doc_id, "d000");

        store
            .set_sparse("m".into(), vec![("d042".into(), SparseVector::default())])
            .await
            .unwrap();
        let after_clear = store
            .query_sparse_from_index("m", &query, None, 1)
            .await
            .unwrap()
            .unwrap();
        assert!(after_clear.is_empty());
        assert!(store
            .ranked_by_scan("m", &query, None, 1)
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn maintain_sparse_index_incremental_beats_full_rebuild_on_10x200_rows() {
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
                .map(|i| Document {
                    id: format!("m{b:02}-{i:04}"),
                    embedding: vec![0.0],
                    text: format!("doc {b} {i}"),
                    source_id: "s".into(),
                    path: format!("b{b:02}.txt"),
                    chunk_schema_id: "schema".into(),
                    chunk_type: "text".into(),
                    heading_path: String::new(),
                    content_hash: format!("h-{b}-{i}"),
                    seen_token: "t".into(),
                })
                .collect();
            let rows: Vec<(String, SparseVector)> = docs
                .iter()
                .map(|d| {
                    let pairs: Vec<(u32, f32)> = (0..32)
                        .map(|_| ((next() % 2000) as u32, (next() % 500 + 1) as f32 / 100.0))
                        .collect();
                    (d.id.clone(), SparseVector::from_pairs(pairs))
                })
                .collect();
            all_batches.push((docs, rows));
        }

        let inc_dir = tempfile::tempdir().unwrap();
        let mut inc = LanceDbInner::open(
            inc_dir.path().to_str().unwrap(),
            1,
            IndexingConfig {
                build_ann_index: false,
                bm25_inverted_index: false,
                sparse_index_min_rows: 1,
                ..IndexingConfig::default()
            },
            false,
        )
        .await
        .unwrap();
        let mut inc_total = std::time::Duration::ZERO;
        for (docs, rows) in &all_batches {
            inc.insert_new(docs.clone()).await.unwrap();
            inc.set_sparse("m".into(), rows.clone()).await.unwrap();
            let start = std::time::Instant::now();
            inc.maintain_sparse_index(false).await.unwrap();
            inc_total += start.elapsed();
        }

        let full_dir = tempfile::tempdir().unwrap();
        let mut full = LanceDbInner::open(
            full_dir.path().to_str().unwrap(),
            1,
            IndexingConfig {
                build_ann_index: false,
                bm25_inverted_index: false,
                sparse_index_min_rows: 1,
                ..IndexingConfig::default()
            },
            false,
        )
        .await
        .unwrap();
        let mut full_total = std::time::Duration::ZERO;
        for (docs, rows) in &all_batches {
            full.insert_new(docs.clone()).await.unwrap();
            full.set_sparse("m".into(), rows.clone()).await.unwrap();
            let start = std::time::Instant::now();
            full.rebuild_sparse_index_from_table().await.unwrap();
            full_total += start.elapsed();
        }

        let manifest = sparse_index::read_manifest(inc_dir.path()).unwrap();
        assert_eq!(manifest.segments.len(), batches);
        assert!(
            inc_total < full_total,
            "inc={inc_total:?} full={full_total:?}"
        );
        eprintln!(
            "maintain_sparse_index 10x200 rows: incremental={:?} full_rebuild={:?} speedup={:.2}x",
            inc_total,
            full_total,
            full_total.as_secs_f64() / inc_total.as_secs_f64().max(1e-9)
        );
    }
}
