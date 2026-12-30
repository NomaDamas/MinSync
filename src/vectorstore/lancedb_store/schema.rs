use super::{
    to_store_error, BM25_TOKENS_COLUMN, DISTANCE_COLUMN, SCORE_COLUMN, SPARSE_INDICES_COLUMN,
    SPARSE_MODEL_COLUMN, SPARSE_VALUES_COLUMN, VECTOR_COLUMN,
};
use crate::bm25::tokenizer::tokenize as bm25_tokenize;
use crate::error::{MinSyncError, Result};
use crate::sparse::SparseVector;
use crate::vectorstore::{Document, DocumentUpdate, QueryHit, StoredChunk, StoredEmbedding};
use arrow_array::builder::{Float32Builder, ListBuilder, StringBuilder, UInt32Builder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt32Type};
use arrow_array::{
    new_null_array, Array, ArrayRef, FixedSizeListArray, ListArray, RecordBatch, StringArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use lancedb::table::FieldMetadataUpdate;
use std::collections::HashMap;
use std::sync::Arc;

const COMPRESSION_META_KEY: &str = "lance-encoding:compression";
const COMPRESSION_LEVEL_META_KEY: &str = "lance-encoding:compression-level";
const BSS_META_KEY: &str = "lance-encoding:bss";
const ZSTD_COMPRESSION: &str = "zstd";
const ZSTD_LEVEL: &str = "3";
const BSS_ON: &str = "on";

fn zstd_metadata() -> HashMap<String, String> {
    HashMap::from([
        (
            COMPRESSION_META_KEY.to_string(),
            ZSTD_COMPRESSION.to_string(),
        ),
        (
            COMPRESSION_LEVEL_META_KEY.to_string(),
            ZSTD_LEVEL.to_string(),
        ),
    ])
}

fn zstd_bss_metadata() -> HashMap<String, String> {
    HashMap::from([
        (
            COMPRESSION_META_KEY.to_string(),
            ZSTD_COMPRESSION.to_string(),
        ),
        (
            COMPRESSION_LEVEL_META_KEY.to_string(),
            ZSTD_LEVEL.to_string(),
        ),
        (BSS_META_KEY.to_string(), BSS_ON.to_string()),
    ])
}

fn indices_item_field() -> Arc<Field> {
    Arc::new(Field::new("item", DataType::UInt32, true).with_metadata(zstd_metadata()))
}

fn values_item_field() -> Arc<Field> {
    Arc::new(Field::new("item", DataType::Float32, true).with_metadata(zstd_bss_metadata()))
}

fn indices_type() -> DataType {
    DataType::List(indices_item_field())
}

fn values_type() -> DataType {
    DataType::List(values_item_field())
}

pub(super) fn sparse_fields() -> Vec<Field> {
    vec![
        Field::new(SPARSE_MODEL_COLUMN, DataType::Utf8, true),
        Field::new(SPARSE_INDICES_COLUMN, indices_type(), true),
        Field::new(SPARSE_VALUES_COLUMN, values_type(), true),
    ]
}

pub(super) fn bm25_tokens_field() -> Field {
    Field::new(BM25_TOKENS_COLUMN, DataType::Utf8, true)
}

pub(super) fn schema(dim: usize) -> Result<SchemaRef> {
    validate_dimension(dim)?;
    let mut fields = vec![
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
    ];
    fields.extend(sparse_fields());
    fields.push(bm25_tokens_field());
    Ok(Arc::new(Schema::new(fields)))
}

pub(super) fn missing_compression_metadata_updates(
    existing: &SchemaRef,
) -> Vec<FieldMetadataUpdate> {
    let mut updates = Vec::new();
    if let Ok(field) = existing.field_with_name(SPARSE_INDICES_COLUMN) {
        if let DataType::List(item) = field.data_type() {
            if item
                .metadata()
                .get(COMPRESSION_META_KEY)
                .map(String::as_str)
                != Some(ZSTD_COMPRESSION)
            {
                updates.push(
                    FieldMetadataUpdate::new(format!("{SPARSE_INDICES_COLUMN}.{}", item.name()))
                        .set(COMPRESSION_META_KEY, ZSTD_COMPRESSION)
                        .set(COMPRESSION_LEVEL_META_KEY, ZSTD_LEVEL),
                );
            }
        }
    }
    if let Ok(field) = existing.field_with_name(SPARSE_VALUES_COLUMN) {
        if let DataType::List(item) = field.data_type() {
            if item
                .metadata()
                .get(COMPRESSION_META_KEY)
                .map(String::as_str)
                != Some(ZSTD_COMPRESSION)
                || item.metadata().get(BSS_META_KEY).map(String::as_str) != Some(BSS_ON)
            {
                updates.push(
                    FieldMetadataUpdate::new(format!("{SPARSE_VALUES_COLUMN}.{}", item.name()))
                        .set(COMPRESSION_META_KEY, ZSTD_COMPRESSION)
                        .set(COMPRESSION_LEVEL_META_KEY, ZSTD_LEVEL)
                        .set(BSS_META_KEY, BSS_ON),
                );
            }
        }
    }
    updates
}

fn data_types_match_ignoring_metadata(actual: &DataType, expected: &DataType) -> bool {
    match (actual, expected) {
        (DataType::List(a), DataType::List(b)) => {
            a.name() == b.name()
                && a.is_nullable() == b.is_nullable()
                && data_types_match_ignoring_metadata(a.data_type(), b.data_type())
        }
        (DataType::FixedSizeList(a, da), DataType::FixedSizeList(b, db)) => {
            da == db
                && a.name() == b.name()
                && a.is_nullable() == b.is_nullable()
                && data_types_match_ignoring_metadata(a.data_type(), b.data_type())
        }
        _ => actual == expected,
    }
}

pub(super) fn validate_schema(schema: &SchemaRef, dim: usize) -> Result<()> {
    validate_dimension(dim)?;
    for expected in sparse_fields() {
        let actual = schema
            .field_with_name(expected.name())
            .map_err(to_store_error)?;
        if !data_types_match_ignoring_metadata(actual.data_type(), expected.data_type()) {
            return Err(MinSyncError::VectorStore(format!(
                "LanceDB column {} must be {}",
                expected.name(),
                expected.data_type()
            )));
        }
    }
    if let Ok(actual) = schema.field_with_name(BM25_TOKENS_COLUMN) {
        if actual.data_type() != &DataType::Utf8 {
            return Err(MinSyncError::VectorStore(format!(
                "LanceDB column {BM25_TOKENS_COLUMN} must be Utf8"
            )));
        }
    }
    for field_name in super::filters::FILTERABLE_FIELDS {
        let field = schema.field_with_name(field_name).map_err(to_store_error)?;
        if field.data_type() != &DataType::Utf8 {
            return Err(MinSyncError::VectorStore(format!(
                "LanceDB column {field_name} must be Utf8"
            )));
        }
    }

    let vector = schema
        .field_with_name(VECTOR_COLUMN)
        .map_err(to_store_error)?;
    match vector.data_type() {
        DataType::FixedSizeList(item, actual_dim)
            if item.data_type() == &DataType::Float32 && *actual_dim == dim as i32 =>
        {
            Ok(())
        }
        DataType::FixedSizeList(item, actual_dim) if item.data_type() == &DataType::Float32 => {
            Err(MinSyncError::VectorStore(format!(
                "dimension mismatch for LanceDB vector column: existing {actual_dim}, requested {dim}"
            )))
        }
        _ => Err(MinSyncError::VectorStore(
            "LanceDB vector column must be FixedSizeList(Float32, dimension)".into(),
        )),
    }
}

pub(super) fn chunks_to_batch(
    chunks: &[StoredChunk],
    dim: usize,
    bm25_language: Option<&str>,
) -> Result<RecordBatch> {
    for chunk in chunks {
        validate_vector(
            &chunk.doc.embedding,
            dim,
            &format!("document {} embedding", chunk.doc.id),
        )?;
    }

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
    let mut indices = ListBuilder::new(UInt32Builder::new()).with_field(indices_item_field());
    let mut values = ListBuilder::new(Float32Builder::new()).with_field(values_item_field());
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
    }

    let bm25_tokens: ArrayRef = match bm25_language {
        Some(language) => {
            let mut builder = StringBuilder::new();
            for chunk in chunks {
                let tokens = bm25_tokenize(&chunk.doc.text, language)?;
                builder.append_value(tokens.join(" "));
            }
            Arc::new(builder.finish())
        }
        None => new_null_array(&DataType::Utf8, chunks.len()),
    };

    let columns: Vec<ArrayRef> = vec![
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
        bm25_tokens,
    ];
    RecordBatch::try_new(schema(dim)?, columns).map_err(to_store_error)
}

pub(super) fn dedupe_chunks(chunks: Vec<StoredChunk>) -> Vec<StoredChunk> {
    let mut last_by_id = HashMap::new();
    for (index, chunk) in chunks.iter().enumerate() {
        last_by_id.insert(chunk.doc.id.clone(), index);
    }
    chunks
        .into_iter()
        .enumerate()
        .filter_map(|(index, chunk)| {
            (last_by_id.get(&chunk.doc.id) == Some(&index)).then_some(chunk)
        })
        .collect()
}

pub(super) fn docs_to_batch(
    docs: &[Document],
    dim: usize,
    bm25_language: Option<&str>,
) -> Result<RecordBatch> {
    for doc in docs {
        validate_vector(
            &doc.embedding,
            dim,
            &format!("document {} embedding", doc.id),
        )?;
    }

    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        docs.iter()
            .map(|doc| Some(doc.embedding.iter().copied().map(Some).collect::<Vec<_>>())),
        dim as i32,
    );
    let strings = |column: fn(&Document) -> &str| -> ArrayRef {
        Arc::new(StringArray::from_iter_values(docs.iter().map(column)))
    };

    let bm25_tokens: ArrayRef = match bm25_language {
        Some(language) => {
            let mut builder = StringBuilder::new();
            for doc in docs {
                let tokens = bm25_tokenize(&doc.text, language)?;
                builder.append_value(tokens.join(" "));
            }
            Arc::new(builder.finish())
        }
        None => new_null_array(&DataType::Utf8, docs.len()),
    };

    let mut columns: Vec<ArrayRef> = vec![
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
    ];
    columns.extend(
        sparse_fields()
            .iter()
            .map(|field| new_null_array(field.data_type(), docs.len())),
    );
    columns.push(bm25_tokens);
    RecordBatch::try_new(schema(dim)?, columns).map_err(to_store_error)
}

pub(super) fn bm25_tokens_to_batch(rows: &[(String, String)]) -> Result<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        bm25_tokens_field(),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|(id, _)| id.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|(_, tokens)| tokens.as_str()),
            )),
        ],
    )
    .map_err(to_store_error)
}

pub(super) fn sparse_rows_to_batch(
    model: &str,
    rows: &[&(String, SparseVector)],
) -> Result<RecordBatch> {
    let mut models = StringBuilder::new();
    let mut indices = ListBuilder::new(UInt32Builder::new()).with_field(indices_item_field());
    let mut values = ListBuilder::new(Float32Builder::new()).with_field(values_item_field());
    for (_, vector) in rows {
        models.append_value(model);
        indices.values().append_slice(vector.indices());
        indices.append(true);
        values.values().append_slice(vector.values());
        values.append(true);
    }
    let mut fields = vec![Field::new("id", DataType::Utf8, false)];
    fields.extend(sparse_fields());
    RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        vec![
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|(id, _)| id.as_str()),
            )),
            Arc::new(models.finish()),
            Arc::new(indices.finish()),
            Arc::new(values.finish()),
        ],
    )
    .map_err(to_store_error)
}

fn sparse_at(indices: &ListArray, values: &ListArray, row: usize) -> Result<Option<SparseVector>> {
    if indices.is_null(row) || values.is_null(row) {
        return Ok(None);
    }
    let row_indices = indices.value(row);
    let row_values = values.value(row);
    SparseVector::new(
        row_indices.as_primitive::<UInt32Type>().values().to_vec(),
        row_values.as_primitive::<Float32Type>().values().to_vec(),
    )
    .map(Some)
    .map_err(|error| {
        MinSyncError::VectorStore(format!("stored sparse vector is malformed: {error}"))
    })
}

fn list_col<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a ListArray> {
    batch
        .column_by_name(name)
        .ok_or_else(|| missing_column(name))?
        .as_any()
        .downcast_ref::<ListArray>()
        .ok_or_else(|| MinSyncError::VectorStore(format!("column {name} has unexpected type")))
}

pub(super) fn batch_to_hash_sparse(batch: &RecordBatch) -> Result<Vec<(String, SparseVector)>> {
    let hashes = string_col(batch, "content_hash")?;
    let indices = list_col(batch, SPARSE_INDICES_COLUMN)?;
    let values = list_col(batch, SPARSE_VALUES_COLUMN)?;
    let mut found = Vec::new();
    for row in 0..batch.num_rows() {
        if let Some(vector) = sparse_at(indices, values, row)? {
            found.push((hashes.value(row).to_string(), vector));
        }
    }
    Ok(found)
}

pub(super) fn count_sparse_batch(
    batch: &RecordBatch,
    builder: &mut crate::sparse::inverted::IndexBuilder,
) -> Result<()> {
    let ids = string_col(batch, "id")?;
    let sources = string_col(batch, "source_id")?;
    let indices = list_col(batch, SPARSE_INDICES_COLUMN)?;
    for row in 0..batch.num_rows() {
        if indices.is_null(row) {
            continue;
        }
        let terms = indices.value(row);
        builder.count_row(
            ids.value(row),
            sources.value(row),
            terms.as_primitive::<UInt32Type>().values(),
        )?;
    }
    Ok(())
}

pub(super) fn add_sparse_batch(
    batch: &RecordBatch,
    builder: &mut crate::sparse::inverted::IndexBuilder,
) -> Result<()> {
    let ids = string_col(batch, "id")?;
    let indices = list_col(batch, SPARSE_INDICES_COLUMN)?;
    let values = list_col(batch, SPARSE_VALUES_COLUMN)?;
    for row in 0..batch.num_rows() {
        if indices.is_null(row) || values.is_null(row) {
            continue;
        }
        let terms = indices.value(row);
        let weights = values.value(row);
        builder.add_row(
            ids.value(row),
            terms.as_primitive::<UInt32Type>().values(),
            weights.as_primitive::<Float32Type>().values(),
        )?;
    }
    Ok(())
}

pub(super) fn score_sparse_batch(
    batch: &RecordBatch,
    query: &SparseVector,
    top: &mut crate::sparse::TopK,
) -> Result<()> {
    let ids = string_col(batch, "id")?;
    let indices = list_col(batch, SPARSE_INDICES_COLUMN)?;
    let values = list_col(batch, SPARSE_VALUES_COLUMN)?;
    for row in 0..batch.num_rows() {
        if indices.is_null(row) || values.is_null(row) {
            continue;
        }
        let row_indices = indices.value(row);
        let row_values = values.value(row);
        let score = crate::sparse::dot_terms(
            query.indices(),
            query.values(),
            row_indices.as_primitive::<UInt32Type>().values(),
            row_values.as_primitive::<Float32Type>().values(),
        );
        top.offer(score, ids.value(row));
    }
    Ok(())
}

pub(super) fn batch_to_sparse_targets(
    batch: &RecordBatch,
) -> Result<Vec<crate::vectorstore::SparseTarget>> {
    let ids = string_col(batch, "id")?;
    let paths = string_col(batch, "path")?;
    let hashes = string_col(batch, "content_hash")?;
    let texts = string_col(batch, "text")?;
    Ok((0..batch.num_rows())
        .map(|row| crate::vectorstore::SparseTarget {
            id: ids.value(row).to_string(),
            path: paths.value(row).to_string(),
            content_hash: hashes.value(row).to_string(),
            text: texts.value(row).to_string(),
        })
        .collect())
}

pub(super) fn updates_to_batch(updates: &[&DocumentUpdate]) -> Result<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("path", DataType::Utf8, false),
        Field::new("heading_path", DataType::Utf8, false),
        Field::new("seen_token", DataType::Utf8, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from_iter_values(
                updates.iter().map(|update| update.id.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                updates.iter().map(|update| update.path.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                updates.iter().map(|update| update.heading_path.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                updates.iter().map(|update| update.seen_token.as_str()),
            )),
        ],
    )
    .map_err(to_store_error)
}

pub(super) fn batch_to_documents(batch: &RecordBatch) -> Result<Vec<Document>> {
    let ids = string_col(batch, "id")?;
    let vectors = batch
        .column_by_name(VECTOR_COLUMN)
        .ok_or_else(|| missing_column(VECTOR_COLUMN))?
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or_else(|| MinSyncError::VectorStore("vector column has unexpected type".into()))?;
    let text = string_col(batch, "text")?;
    let source_ids = string_col(batch, "source_id")?;
    let paths = string_col(batch, "path")?;
    let schemas = string_col(batch, "chunk_schema_id")?;
    let chunk_types = string_col(batch, "chunk_type")?;
    let headings = string_col(batch, "heading_path")?;
    let hashes = string_col(batch, "content_hash")?;
    let tokens = string_col(batch, "seen_token")?;

    let mut docs = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        let vector = vectors
            .value(row)
            .as_primitive::<Float32Type>()
            .values()
            .to_vec();
        docs.push(Document {
            id: ids.value(row).to_string(),
            embedding: vector,
            text: text.value(row).to_string(),
            source_id: source_ids.value(row).to_string(),
            path: paths.value(row).to_string(),
            chunk_schema_id: schemas.value(row).to_string(),
            chunk_type: chunk_types.value(row).to_string(),
            heading_path: headings.value(row).to_string(),
            content_hash: hashes.value(row).to_string(),
            seen_token: tokens.value(row).to_string(),
        });
    }
    Ok(docs)
}

pub(super) fn batch_to_stored_chunks(
    batch: &RecordBatch,
) -> Result<Vec<crate::vectorstore::StoredChunk>> {
    let ids = string_col(batch, "id")?;
    let text = string_col(batch, "text")?;
    let source_ids = string_col(batch, "source_id")?;
    let paths = string_col(batch, "path")?;
    let schemas = string_col(batch, "chunk_schema_id")?;
    let chunk_types = string_col(batch, "chunk_type")?;
    let headings = string_col(batch, "heading_path")?;
    let hashes = string_col(batch, "content_hash")?;
    let tokens = string_col(batch, "seen_token")?;
    let models = string_col(batch, SPARSE_MODEL_COLUMN)?;
    let indices = list_col(batch, SPARSE_INDICES_COLUMN)?;
    let values = list_col(batch, SPARSE_VALUES_COLUMN)?;

    let mut chunks = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        let sparse = if models.is_null(row) {
            None
        } else {
            sparse_at(indices, values, row)?.map(|vector| (models.value(row).to_string(), vector))
        };
        chunks.push(crate::vectorstore::StoredChunk {
            doc: Document {
                id: ids.value(row).to_string(),
                embedding: Vec::new(),
                text: text.value(row).to_string(),
                source_id: source_ids.value(row).to_string(),
                path: paths.value(row).to_string(),
                chunk_schema_id: schemas.value(row).to_string(),
                chunk_type: chunk_types.value(row).to_string(),
                heading_path: headings.value(row).to_string(),
                content_hash: hashes.value(row).to_string(),
                seen_token: tokens.value(row).to_string(),
            },
            sparse,
        });
    }
    Ok(chunks)
}

pub(super) fn batch_to_hash_embeddings(batch: &RecordBatch) -> Result<Vec<(String, Vec<f32>)>> {
    let hashes = string_col(batch, "content_hash")?;
    let vectors = batch
        .column_by_name(VECTOR_COLUMN)
        .ok_or_else(|| missing_column(VECTOR_COLUMN))?
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or_else(|| MinSyncError::VectorStore("vector column has unexpected type".into()))?;
    Ok((0..batch.num_rows())
        .map(|row| {
            let vector = vectors
                .value(row)
                .as_primitive::<Float32Type>()
                .values()
                .to_vec();
            (hashes.value(row).to_string(), vector)
        })
        .collect())
}

pub(super) fn batch_to_stored_embeddings(batch: &RecordBatch) -> Result<Vec<StoredEmbedding>> {
    let ids = string_col(batch, "id")?;
    let paths = string_col(batch, "path")?;
    let hashes = string_col(batch, "content_hash")?;
    let vectors = batch
        .column_by_name(VECTOR_COLUMN)
        .ok_or_else(|| missing_column(VECTOR_COLUMN))?
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or_else(|| MinSyncError::VectorStore("vector column has unexpected type".into()))?;
    Ok((0..batch.num_rows())
        .map(|row| StoredEmbedding {
            id: ids.value(row).to_string(),
            path: paths.value(row).to_string(),
            content_hash: hashes.value(row).to_string(),
            embedding: vectors
                .value(row)
                .as_primitive::<Float32Type>()
                .values()
                .to_vec(),
        })
        .collect())
}

pub(super) fn batch_to_query_hits(batch: &RecordBatch) -> Result<Vec<QueryHit>> {
    let ids = string_col(batch, "id")?;
    let paths = string_col(batch, "path")?;
    let headings = string_col(batch, "heading_path")?;
    let chunk_types = string_col(batch, "chunk_type")?;
    let texts = string_col(batch, "text")?;
    let hashes = string_col(batch, "content_hash")?;
    let distances = batch
        .column_by_name(DISTANCE_COLUMN)
        .ok_or_else(|| missing_column(DISTANCE_COLUMN))?
        .as_primitive::<Float32Type>();

    let mut hits = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        let distance = distances.value(row);
        hits.push(QueryHit {
            doc_id: ids.value(row).to_string(),
            path: paths.value(row).to_string(),
            heading_path: headings.value(row).to_string(),
            chunk_type: chunk_types.value(row).to_string(),
            text: texts.value(row).to_string(),
            score: 1.0 - distance,
            content_hash: hashes.value(row).to_string(),
        });
    }
    Ok(hits)
}

pub(super) fn batch_to_scored_hits(
    batch: &RecordBatch,
    scored: &HashMap<String, f32>,
) -> Result<Vec<QueryHit>> {
    let ids = string_col(batch, "id")?;
    let paths = string_col(batch, "path")?;
    let headings = string_col(batch, "heading_path")?;
    let chunk_types = string_col(batch, "chunk_type")?;
    let texts = string_col(batch, "text")?;
    let hashes = string_col(batch, "content_hash")?;
    Ok((0..batch.num_rows())
        .filter_map(|row| {
            let score = *scored.get(ids.value(row))?;
            Some(QueryHit {
                doc_id: ids.value(row).to_string(),
                path: paths.value(row).to_string(),
                heading_path: headings.value(row).to_string(),
                chunk_type: chunk_types.value(row).to_string(),
                text: texts.value(row).to_string(),
                score,
                content_hash: hashes.value(row).to_string(),
            })
        })
        .collect())
}

pub(super) fn batch_to_fts_hits(batch: &RecordBatch) -> Result<Vec<QueryHit>> {
    let ids = string_col(batch, "id")?;
    let paths = string_col(batch, "path")?;
    let headings = string_col(batch, "heading_path")?;
    let chunk_types = string_col(batch, "chunk_type")?;
    let texts = string_col(batch, "text")?;
    let hashes = string_col(batch, "content_hash")?;
    let scores = batch
        .column_by_name(SCORE_COLUMN)
        .ok_or_else(|| missing_column(SCORE_COLUMN))?
        .as_primitive_opt::<Float32Type>()
        .ok_or_else(|| {
            MinSyncError::VectorStore(format!("column {SCORE_COLUMN} has unexpected type"))
        })?;
    let mut hits = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        if scores.is_null(row) {
            continue;
        }
        let score = scores.value(row);
        if !score.is_finite() || score <= 0.0 {
            continue;
        }
        hits.push(QueryHit {
            doc_id: ids.value(row).to_string(),
            path: paths.value(row).to_string(),
            heading_path: headings.value(row).to_string(),
            chunk_type: chunk_types.value(row).to_string(),
            text: texts.value(row).to_string(),
            score,
            content_hash: hashes.value(row).to_string(),
        });
    }
    Ok(hits)
}

pub(super) fn dedupe_documents(docs: Vec<Document>) -> Vec<Document> {
    let mut last_by_id = HashMap::new();
    for (index, doc) in docs.iter().enumerate() {
        last_by_id.insert(doc.id.clone(), index);
    }
    docs.into_iter()
        .enumerate()
        .filter_map(|(index, doc)| (last_by_id.get(&doc.id) == Some(&index)).then_some(doc))
        .collect()
}

pub(super) fn validate_vector(vector: &[f32], dim: usize, label: &str) -> Result<()> {
    if vector.len() != dim {
        return Err(MinSyncError::VectorStore(format!(
            "{label} dimension {} does not match LanceDB table dimension {dim}",
            vector.len()
        )));
    }
    if vector.iter().any(|value| !value.is_finite()) {
        return Err(MinSyncError::VectorStore(format!(
            "{label} contains non-finite values"
        )));
    }
    Ok(())
}

pub(super) fn validate_dimension(dim: usize) -> Result<()> {
    if dim == 0 || dim > i32::MAX as usize {
        return Err(MinSyncError::VectorStore(format!(
            "invalid LanceDB vector dimension: {dim}"
        )));
    }
    Ok(())
}

pub(super) fn string_col<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a StringArray> {
    batch
        .column_by_name(name)
        .ok_or_else(|| missing_column(name))?
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| MinSyncError::VectorStore(format!("column {name} has unexpected type")))
}

pub(super) fn missing_column(name: &str) -> MinSyncError {
    MinSyncError::VectorStore(format!("missing LanceDB column {name}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(id: &str, embedding: Vec<f32>) -> Document {
        Document {
            id: id.to_string(),
            embedding,
            text: format!("text {id}"),
            source_id: "source-1".to_string(),
            path: format!("{id}.txt"),
            chunk_schema_id: "schema-1".to_string(),
            chunk_type: "text".to_string(),
            heading_path: String::new(),
            content_hash: format!("hash-{id}"),
            seen_token: "token".to_string(),
        }
    }

    #[test]
    fn test_docs_to_batch_roundtrip() {
        let docs = vec![doc("a", vec![1.0, 0.0]), doc("b", vec![0.5, 0.5])];

        let batch = docs_to_batch(&docs, 2, Some("multilingual")).expect("convert to batch");
        let roundtripped = batch_to_documents(&batch).expect("convert back");

        assert_eq!(roundtripped.len(), docs.len());
        for (actual, expected) in roundtripped.iter().zip(&docs) {
            assert_eq!(actual.id, expected.id);
            assert_eq!(actual.embedding, expected.embedding);
            assert_eq!(actual.text, expected.text);
            assert_eq!(actual.source_id, expected.source_id);
            assert_eq!(actual.path, expected.path);
            assert_eq!(actual.chunk_schema_id, expected.chunk_schema_id);
            assert_eq!(actual.chunk_type, expected.chunk_type);
            assert_eq!(actual.heading_path, expected.heading_path);
            assert_eq!(actual.content_hash, expected.content_hash);
            assert_eq!(actual.seen_token, expected.seen_token);
        }
    }

    #[test]
    fn test_docs_to_batch_rejects_wrong_dimension() {
        let docs = vec![doc("a", vec![1.0, 0.0, 0.0])];

        assert!(docs_to_batch(&docs, 2, Some("multilingual")).is_err());
    }

    #[test]
    fn test_dedupe_documents_last_wins() {
        let docs = vec![
            doc("a", vec![1.0, 0.0]),
            doc("b", vec![0.0, 1.0]),
            Document {
                text: "replacement".to_string(),
                ..doc("a", vec![0.5, 0.5])
            },
        ];

        let deduped = dedupe_documents(docs);

        assert_eq!(deduped.len(), 2);
        assert_eq!(deduped[1].id, "a");
        assert_eq!(deduped[1].text, "replacement");
    }

    #[test]
    fn test_validate_vector() {
        assert!(validate_vector(&[1.0, 2.0], 2, "v").is_ok());
        assert!(validate_vector(&[1.0], 2, "v").is_err());
        assert!(validate_vector(&[1.0, f32::NAN], 2, "v").is_err());
    }

    #[test]
    fn test_validate_dimension() {
        assert!(validate_dimension(1).is_ok());
        assert!(validate_dimension(0).is_err());
        assert!(validate_dimension(i32::MAX as usize + 1).is_err());
    }

    #[test]
    fn test_validate_schema_detects_mismatch() {
        let four = schema(4).expect("schema");
        assert!(validate_schema(&four, 4).is_ok());
        assert!(validate_schema(&four, 3).is_err());
    }
}
