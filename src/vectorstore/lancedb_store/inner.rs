use super::bm25_index;
use super::filters::{
    column_in_filter, filter_to_sql, has_sparse_filter, id_in_filter, missing_sparse_filter,
};
use super::index::{
    bm25_fts_index_ready, bm25_fts_segment_count, compact_if_fragmented, compaction_options,
    drop_bm25_fts_index, maintain_bm25_fts_index, maintain_index, maintain_scalar_indexes,
    DEFAULT_CHECKPOINT_BM25_UNINDEXED_THRESHOLD, DEFAULT_CHECKPOINT_SCALAR_UNINDEXED_THRESHOLD,
};
use super::schema::{
    add_sparse_batch, batch_to_documents, batch_to_fts_hits, batch_to_hash_embeddings,
    batch_to_hash_sparse, batch_to_query_hits, batch_to_scored_hits, batch_to_sparse_targets,
    batch_to_stored_chunks, bm25_tokens_field, bm25_tokens_to_batch, count_sparse_batch,
    dedupe_documents, docs_to_batch, schema, score_sparse_batch, sparse_fields,
    sparse_rows_to_batch, string_col, updates_to_batch, validate_schema, validate_vector,
};
use super::sparse_index::{self, Scope};
use super::{
    to_store_error, IndexingConfig, BM25_TOKENS_COLUMN, DISTANCE_COLUMN, DISTANCE_TYPE,
    SCORE_COLUMN, SPARSE_INDICES_COLUMN, SPARSE_MODEL_COLUMN, SPARSE_VALUES_COLUMN, TABLE_NAME,
    VECTOR_COLUMN,
};
use crate::bm25::tokenizer::tokenize as bm25_tokenize;
use crate::bm25::Bm25ScanScorer;
use crate::error::{MinSyncError, Result};
use crate::sparse::inverted::IndexBuilder;
use crate::sparse::{SparseVector, TopK};
use crate::types::IndexState;
use crate::vectorstore::{Document, DocumentUpdate, Filter, QueryHit, SparseTarget, StoredChunk};
use arrow_array::{Array, RecordBatch, RecordBatchIterator, RecordBatchReader};
use arrow_schema::Schema;
use futures::TryStreamExt;
use lancedb::index::scalar::FullTextSearchQuery;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use lancedb::table::NewColumnTransform;
use lancedb::table::OptimizeAction;
use lancedb::{Connection, Table};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

const RESCORE_CHUNK: usize = 512;
const INSERT_SUB_BATCH: usize = 1024;
const BM25_BACKFILL_BATCH: usize = 1024;
const BM25_META_FILE: &str = "bm25-fts-meta.json";

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct Bm25FtsMeta {
    language: String,
    single_source_id: Option<String>,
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
        let table = if table_names.iter().any(|name| name == TABLE_NAME) {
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
            table
        } else if read_only {
            return Err(MinSyncError::NeverSynced);
        } else {
            conn.create_empty_table(TABLE_NAME, schema(dim)?)
                .execute()
                .await
                .map_err(to_store_error)?
        };

        Ok(Self {
            conn,
            table,
            dim,
            indexing,
            store_dir: PathBuf::from(uri),
            read_only,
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

    pub(super) async fn upsert(&self, docs: Vec<Document>) -> Result<()> {
        if docs.is_empty() {
            return Ok(());
        }
        let bm25_lang = self.bm25_tokens_language();
        if bm25_lang.is_none() {
            self.remove_bm25_meta();
        } else {
            self.record_inserted_sources(&docs)?;
        }
        let docs = dedupe_documents(docs);
        let batch = docs_to_batch(&docs, self.dim, bm25_lang)?;
        self.merge_by_id(batch, true).await
    }

    pub(super) async fn insert_new(&self, docs: Vec<Document>) -> Result<()> {
        if docs.is_empty() {
            return Ok(());
        }
        let bm25_lang = self.bm25_tokens_language();
        if bm25_lang.is_none() {
            self.remove_bm25_meta();
        } else {
            self.record_inserted_sources(&docs)?;
        }
        let docs = dedupe_documents(docs);
        let batch_schema = schema(self.dim)?;
        let dim = self.dim;
        let bm25_lang_owned = bm25_lang.map(str::to_string);
        let mut iter = docs.into_iter();
        let batches = std::iter::from_fn(move || {
            let chunk: Vec<Document> = iter.by_ref().take(INSERT_SUB_BATCH).collect();
            if chunk.is_empty() {
                return None;
            }
            Some(
                docs_to_batch(&chunk, dim, bm25_lang_owned.as_deref())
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
        Ok(())
    }

    pub(super) async fn update(&self, updates: Vec<DocumentUpdate>) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        let mut last: std::collections::HashMap<&str, &DocumentUpdate> =
            std::collections::HashMap::with_capacity(updates.len());
        for update in &updates {
            last.insert(update.id.as_str(), update);
        }
        let mut ordered: Vec<&DocumentUpdate> = last.into_values().collect();
        ordered.sort_by(|a, b| a.id.cmp(&b.id));
        let batch = updates_to_batch(&ordered)?;
        self.merge_by_id(batch, false).await
    }

    async fn merge_by_id(&self, batch: RecordBatch, insert_new: bool) -> Result<()> {
        let batch_schema = batch.schema();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], batch_schema);
        let mut merge = self.table.merge_insert(&["id"]);
        merge.when_matched_update_all(None);
        if insert_new {
            merge.when_not_matched_insert_all();
        }
        merge
            .execute(Box::new(reader))
            .await
            .map_err(to_store_error)?;
        Ok(())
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

    pub(super) async fn delete_by_filter(&self, filter: Filter) -> Result<usize> {
        let sql = filter_to_sql(&filter)?;
        if self
            .table
            .count_rows(Some(sql.clone()))
            .await
            .map_err(to_store_error)?
            == 0
        {
            return Ok(0);
        }
        let result = self.table.delete(&sql).await.map_err(to_store_error)?;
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
        &self,
        model: String,
        rows: Vec<(String, SparseVector)>,
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let mut last: HashMap<&str, &(String, SparseVector)> = HashMap::with_capacity(rows.len());
        for row in &rows {
            last.insert(row.0.as_str(), row);
        }
        let mut ordered: Vec<&(String, SparseVector)> = last.into_values().collect();
        ordered.sort_by(|a, b| a.0.cmp(&b.0));
        let batch = sparse_rows_to_batch(&model, &ordered)?;
        self.merge_by_id(batch, false).await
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
        let ranked = match self
            .ranked_from_index(&model, &vector, filter.as_ref(), topk)
            .await?
        {
            Some(ranked) => ranked,
            None => {
                self.ranked_by_scan(&model, &vector, filter.as_ref(), topk)
                    .await?
            }
        };
        if ranked.is_empty() {
            return Ok(Vec::new());
        }
        let scored: HashMap<String, f32> = ranked
            .iter()
            .map(|(score, id)| (id.clone(), *score))
            .collect();
        let batches: Vec<RecordBatch> = self
            .table
            .query()
            .only_if(id_in_filter(ranked.iter().map(|(_, id)| id.as_str())))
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
        let mut by_id: HashMap<String, QueryHit> = HashMap::new();
        for batch in &batches {
            for hit in batch_to_scored_hits(batch, &scored)? {
                by_id.insert(hit.doc_id.clone(), hit);
            }
        }
        Ok(ranked
            .into_iter()
            .filter_map(|(_, id)| by_id.remove(&id))
            .collect())
    }

    pub(super) async fn query_bm25(
        &self,
        query: String,
        language: String,
        filter: Option<Filter>,
        topk: usize,
    ) -> Result<Vec<QueryHit>> {
        if topk == 0 {
            return Ok(Vec::new());
        }
        let query_tokens = bm25_tokenize(&query, &language)?;
        if query_tokens.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(hits) = self
            .bm25_hits_from_fts(&language, &query_tokens, filter.as_ref(), topk)
            .await?
        {
            return Ok(hits);
        }
        let ranked = self
            .bm25_ranked_by_scan(&language, &query_tokens, filter.as_ref(), topk)
            .await?;
        if ranked.is_empty() {
            return Ok(Vec::new());
        }
        let scored: HashMap<String, f32> = ranked
            .iter()
            .map(|(score, id)| (id.clone(), *score))
            .collect();
        let batches: Vec<RecordBatch> = self
            .table
            .query()
            .only_if(id_in_filter(ranked.iter().map(|(_, id)| id.as_str())))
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
        let mut by_id: HashMap<String, QueryHit> = HashMap::new();
        for batch in &batches {
            for hit in batch_to_scored_hits(batch, &scored)? {
                by_id.insert(hit.doc_id.clone(), hit);
            }
        }
        Ok(ranked
            .into_iter()
            .filter_map(|(_, id)| by_id.remove(&id))
            .collect())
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
        let Some(mut meta) = self.read_bm25_meta() else {
            return Ok(());
        };
        let Some(expected) = meta.single_source_id.as_deref() else {
            return Ok(());
        };
        if docs.iter().any(|doc| doc.source_id != expected) {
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

    async fn bm25_hits_from_fts(
        &self,
        language: &str,
        query_tokens: &[String],
        filter: Option<&Filter>,
        topk: usize,
    ) -> Result<Option<Vec<QueryHit>>> {
        if !self.indexing.bm25_inverted_index {
            return Ok(None);
        }
        let Some(meta) = self.read_bm25_meta() else {
            return Ok(None);
        };
        if meta.language != language {
            return Ok(None);
        }
        let Some(segments) = bm25_fts_segment_count(&self.table).await? else {
            return Ok(None);
        };
        let effective_filter =
            match simplify_source_filter(filter, meta.single_source_id.as_deref()) {
                SimplifiedFilter::Nothing => return Ok(Some(Vec::new())),
                SimplifiedFilter::Everything => None,
                SimplifiedFilter::Remaining(rem) => {
                    if segments > 1 {
                        return Ok(None);
                    }
                    Some(rem)
                }
            };
        let fts = FullTextSearchQuery::new(query_tokens.join(" "))
            .with_column(BM25_TOKENS_COLUMN.to_string())
            .map_err(to_store_error)?;
        let mut query = self
            .table
            .query()
            .full_text_search(fts)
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
        if let Some(filter) = effective_filter.as_ref() {
            query = query.only_if(filter_to_sql(filter)?);
        }
        let batches: Vec<RecordBatch> = match query.execute().await {
            Ok(stream) => match stream.try_collect().await {
                Ok(batches) => batches,
                Err(error) => {
                    tracing::warn!("bm25 fts query stream failed, scanning instead: {error}");
                    return Ok(None);
                }
            },
            Err(error) => {
                tracing::warn!("bm25 fts query failed, scanning instead: {error}");
                return Ok(None);
            }
        };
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
        Ok(Some(hits))
    }

    async fn bm25_ranked_by_scan(
        &self,
        language: &str,
        query_tokens: &[String],
        filter: Option<&Filter>,
        topk: usize,
    ) -> Result<Vec<(f32, String)>> {
        if topk == 0 || query_tokens.is_empty() {
            return Ok(Vec::new());
        }
        let schema = self.table.schema().await.map_err(to_store_error)?;
        let has_tokens_col = schema.field_with_name(BM25_TOKENS_COLUMN).is_ok();
        let reuse_stored_tokens = has_tokens_col
            && match self.read_bm25_meta() {
                Some(meta) => meta.language == language,
                None => self.indexing.bm25_language == language,
            };
        let mut query = if reuse_stored_tokens {
            self.table
                .query()
                .select(Select::columns(&["id", "text", BM25_TOKENS_COLUMN]))
        } else {
            self.table.query().select(Select::columns(&["id", "text"]))
        };
        if let Some(filter) = filter {
            query = query.only_if(filter_to_sql(filter)?);
        }
        let mut stream = query.execute().await.map_err(to_store_error)?;
        let mut scorer = Bm25ScanScorer::new(query_tokens);
        while let Some(batch) = stream.try_next().await.map_err(to_store_error)? {
            let ids = string_col(&batch, "id")?;
            let texts = string_col(&batch, "text")?;
            let stored_tokens = if reuse_stored_tokens {
                Some(string_col(&batch, BM25_TOKENS_COLUMN)?)
            } else {
                None
            };
            for row in 0..batch.num_rows() {
                let id = ids.value(row);
                if let Some(col) = stored_tokens {
                    if !col.is_null(row) {
                        scorer.observe_tokens(id, col.value(row).split_ascii_whitespace());
                        continue;
                    }
                }
                let tokens = bm25_tokenize(texts.value(row), language)?;
                scorer.observe_tokens(id, tokens.iter().map(String::as_str));
            }
        }
        Ok(scorer.finish(topk))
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

    async fn ranked_from_index(
        &self,
        model: &str,
        vector: &SparseVector,
        filter: Option<&Filter>,
        topk: usize,
    ) -> Result<Option<Vec<(f32, String)>>> {
        if !self.indexing.sparse_inverted_index {
            return Ok(None);
        }
        let Some(file) = sparse_index::open(&self.store_dir) else {
            return Ok(None);
        };
        let (version, timestamp) = self.table_identity().await?;
        if !sparse_index::describes(file.meta(), model, version, timestamp) {
            return Ok(None);
        }
        match sparse_index::scope(filter, file.meta()) {
            Scope::Unknown => Ok(None),
            Scope::Nothing => Ok(Some(Vec::new())),
            Scope::Everything => {
                let candidates = match file.candidates(vector, topk) {
                    Ok(candidates) => candidates,
                    Err(error) => {
                        tracing::warn!("sparse inverted index failed, scanning instead: {error}");
                        return Ok(None);
                    }
                };
                if candidates.len() > sparse_index::max_candidates(file.len()) {
                    return Ok(None);
                }
                self.rescore(model, vector, &candidates, topk)
                    .await
                    .map(Some)
            }
        }
    }

    async fn rescore(
        &self,
        model: &str,
        vector: &SparseVector,
        ids: &[String],
        topk: usize,
    ) -> Result<Vec<(f32, String)>> {
        let mut top = TopK::new(topk);
        for chunk in ids.chunks(RESCORE_CHUNK) {
            let predicate = format!(
                "({}) AND {}",
                id_in_filter(chunk.iter().map(String::as_str)),
                has_sparse_filter(model)
            );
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
            while let Some(batch) = stream.try_next().await.map_err(to_store_error)? {
                score_sparse_batch(&batch, vector, &mut top)?;
            }
        }
        Ok(top.into_sorted())
    }

    async fn build_sparse_index(&self) -> Result<bool> {
        let Some((model, source_id)) = self.sparse_model_and_source().await? else {
            sparse_index::remove(&self.store_dir)?;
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
            return Ok(false);
        }
        if self
            .table
            .count_rows(Some(missing_sparse_filter(&model)))
            .await
            .map_err(to_store_error)?
            > 0
        {
            sparse_index::remove(&self.store_dir)?;
            return Ok(false);
        }
        let (version, timestamp) = self.table_identity().await?;
        if let Some(file) = sparse_index::open(&self.store_dir) {
            if sparse_index::describes(file.meta(), &model, version, timestamp)
                && file.meta().source_id == source_id
            {
                return Ok(true);
            }
        }
        let mut builder = IndexBuilder::new(
            &sparse_index::index_path(&self.store_dir),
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
        Ok(builder.finish()?.is_some())
    }

    async fn sparse_model_and_source(&self) -> Result<Option<(String, String)>> {
        let mut stream = self
            .table
            .query()
            .only_if("sparse_model IS NOT NULL")
            .select(Select::columns(&[SPARSE_MODEL_COLUMN, "source_id"]))
            .execute()
            .await
            .map_err(to_store_error)?;
        let mut found: Option<(String, String)> = None;
        while let Some(batch) = stream.try_next().await.map_err(to_store_error)? {
            let models = string_col(&batch, SPARSE_MODEL_COLUMN)?;
            let sources = string_col(&batch, "source_id")?;
            for row in 0..batch.num_rows() {
                if models.is_null(row) {
                    continue;
                }
                let pair = (
                    models.value(row).to_string(),
                    sources.value(row).to_string(),
                );
                match &found {
                    None => found = Some(pair),
                    Some(first) if *first != pair => return Ok(None),
                    Some(_) => {}
                }
            }
        }
        Ok(found)
    }

    pub(super) async fn flush(&self) -> Result<()> {
        compact_if_fragmented(
            &self.table,
            self.indexing.compact_fragment_threshold,
            self.indexing.compact_target_rows,
        )
        .await?;
        maintain_scalar_indexes(&self.table, 1).await?;
        maintain_index(&self.table, &self.indexing).await?;
        self.maintain_bm25_index(1, false).await?;
        self.prune().await?;
        self.maintain_sparse_index().await
    }

    pub(super) async fn optimize(&self) -> Result<()> {
        self.table
            .optimize(OptimizeAction::Compact {
                options: compaction_options(self.indexing.compact_target_rows),
                remap_options: None,
            })
            .await
            .map_err(to_store_error)?;
        maintain_scalar_indexes(&self.table, 1).await?;
        maintain_index(&self.table, &self.indexing).await?;
        self.maintain_bm25_index(1, true).await?;
        self.prune().await?;
        self.maintain_sparse_index().await
    }

    async fn maintain_sparse_index(&self) -> Result<()> {
        if self.read_only {
            return Ok(());
        }
        sparse_index::cleanup_interrupted_builds(&self.store_dir)?;
        if !self.indexing.sparse_inverted_index {
            return sparse_index::remove(&self.store_dir);
        }
        self.build_sparse_index().await.map(|_| ())
    }

    pub(super) async fn checkpoint(&self) -> Result<()> {
        compact_if_fragmented(
            &self.table,
            self.indexing.compact_fragment_threshold,
            self.indexing.compact_target_rows,
        )
        .await?;
        maintain_scalar_indexes(&self.table, DEFAULT_CHECKPOINT_SCALAR_UNINDEXED_THRESHOLD).await?;
        self.maintain_bm25_index(DEFAULT_CHECKPOINT_BM25_UNINDEXED_THRESHOLD, false)
            .await?;
        self.prune().await
    }

    async fn prune(&self) -> Result<()> {
        self.table
            .optimize(OptimizeAction::Prune {
                older_than: Some(chrono::Duration::minutes(10)),
                delete_unverified: Some(false),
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
        let Some(file) = sparse_index::open(&self.store_dir) else {
            return Ok(false);
        };
        let (version, timestamp) = self.table_identity().await?;
        Ok(sparse_index::matches_table(file.meta(), version, timestamp))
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
    async fn selective_queries_rescore_index_candidates_and_broad_queries_scan() {
        let dir = tempfile::tempdir().unwrap();
        let store = LanceDbInner::open(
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
        let indexed = store.ranked_from_index("m", &query, None, 1).await.unwrap();
        assert_eq!(indexed, Some(vec![(3.0, "d042".into())]));
        assert_eq!(
            indexed.unwrap(),
            store.ranked_by_scan("m", &query, None, 1).await.unwrap()
        );
        let broad = SparseVector::from_pairs([(0, 1.0)]);
        assert_eq!(
            store.ranked_from_index("m", &broad, None, 1).await.unwrap(),
            None
        );
        store
            .set_sparse("m".into(), vec![("d042".into(), SparseVector::default())])
            .await
            .unwrap();
        assert_eq!(
            store.ranked_from_index("m", &query, None, 1).await.unwrap(),
            None
        );
        assert!(store
            .ranked_by_scan("m", &query, None, 1)
            .await
            .unwrap()
            .is_empty());
    }
}
