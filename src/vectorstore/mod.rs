pub mod lancedb_store;
pub mod memory;
pub mod similarity;

use crate::error::Result;
use crate::types::IndexState;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub embedding: Vec<f32>,
    pub text: String,
    pub source_id: String,
    pub path: String,
    pub chunk_schema_id: String,
    pub chunk_type: String,
    pub heading_path: String,
    pub content_hash: String,
    pub seen_token: String,
}

#[derive(Debug, Clone)]
pub struct StoredEmbedding {
    pub id: String,
    pub path: String,
    pub content_hash: String,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentUpdate {
    pub id: String,
    pub seen_token: String,
    pub path: String,
    pub heading_path: String,
}

#[derive(Debug, Clone)]
pub struct QueryHit {
    pub doc_id: String,
    pub path: String,
    pub heading_path: String,
    pub chunk_type: String,
    pub text: String,
    pub score: f32,
    pub content_hash: String,
}

#[derive(Debug, Clone)]
pub struct SparseTarget {
    pub id: String,
    pub path: String,
    pub content_hash: String,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct StoredChunk {
    pub doc: Document,
    pub sparse: Option<(String, SparseVector)>,
}

#[derive(Debug, Clone)]
pub enum Filter {
    Eq(String, String),
    Neq(String, String),
    In(String, Vec<String>),
    NotIn(String, Vec<String>),
    And(Vec<Filter>),
}

pub trait VectorStore: Send + Sync {
    fn upsert(&mut self, docs: &[Document]) -> Result<()>;
    fn insert_new(&mut self, docs: &[Document]) -> Result<()> {
        self.upsert(docs)
    }
    fn insert_new_owned(&mut self, docs: Vec<Document>) -> Result<()> {
        self.insert_new(&docs)
    }
    fn insert_new_chunks(&mut self, chunks: Vec<StoredChunk>) -> Result<()> {
        if chunks.is_empty() {
            return Ok(());
        }
        let mut docs = Vec::with_capacity(chunks.len());
        let mut by_model: std::collections::BTreeMap<String, Vec<(String, SparseVector)>> =
            std::collections::BTreeMap::new();
        for chunk in chunks {
            if let Some((model, vector)) = chunk.sparse {
                by_model
                    .entry(model)
                    .or_default()
                    .push((chunk.doc.id.clone(), vector));
            }
            docs.push(chunk.doc);
        }
        self.insert_new_owned(docs)?;
        for (model, rows) in by_model {
            self.set_sparse(&model, &rows)?;
        }
        Ok(())
    }
    fn update(&mut self, updates: &[DocumentUpdate]) -> Result<()>;
    fn fetch(&self, ids: &[String]) -> Result<Vec<Document>>;
    fn fetch_embeddings_by_content_hash(
        &self,
        _content_hashes: &[String],
    ) -> Result<std::collections::HashMap<String, Vec<f32>>> {
        Ok(std::collections::HashMap::new())
    }
    fn documents(&self) -> Result<Vec<Document>> {
        Ok(Vec::new())
    }
    fn embeddings(&self) -> Result<Vec<StoredEmbedding>> {
        Ok(self
            .documents()?
            .into_iter()
            .map(|doc| StoredEmbedding {
                id: doc.id,
                path: doc.path,
                content_hash: doc.content_hash,
                embedding: doc.embedding,
            })
            .collect())
    }
    fn scan_chunks(&self, after: Option<&str>, limit: usize) -> Result<Vec<StoredChunk>>;
    fn existing_ids(&self, ids: &[String]) -> Result<std::collections::HashSet<String>> {
        Ok(self.fetch(ids)?.into_iter().map(|doc| doc.id).collect())
    }
    fn delete_by_filter(&mut self, filter: &Filter) -> Result<usize>;
    fn query(&self, vector: &[f32], filter: Option<&Filter>, topk: usize) -> Result<Vec<QueryHit>>;

    fn rows_missing_sparse(
        &self,
        model: &str,
        scope: Option<&Filter>,
        limit: usize,
    ) -> Result<Vec<SparseTarget>>;
    fn count_missing_sparse(&self, model: &str) -> Result<usize>;
    fn set_sparse(&mut self, model: &str, rows: &[(String, SparseVector)]) -> Result<()>;
    fn fetch_sparse_by_content_hash(
        &self,
        model: &str,
        content_hashes: &[String],
    ) -> Result<std::collections::HashMap<String, SparseVector>>;
    fn query_sparse(
        &self,
        model: &str,
        vector: &SparseVector,
        filter: Option<&Filter>,
        topk: usize,
    ) -> Result<Vec<QueryHit>>;
    fn query_bm25(
        &self,
        query: &str,
        language: &str,
        filter: Option<&Filter>,
        topk: usize,
    ) -> Result<Vec<QueryHit>> {
        let _ = (query, language, filter, topk);
        Ok(Vec::new())
    }
    fn flush(&mut self) -> Result<()>;
    fn optimize(&mut self) -> Result<()> {
        self.flush()
    }
    fn checkpoint(&mut self) -> Result<()> {
        Ok(())
    }
    fn doc_count(&self) -> usize;
    fn all_paths(&self) -> Vec<String>;
    fn index_state(&self) -> Result<Option<IndexState>> {
        Ok(None)
    }
}

use crate::config::Config;
use crate::error::MinSyncError;
use crate::sparse::SparseVector;
use std::path::Path;

pub fn create_vectorstore(config: &Config, store_path: &Path) -> Result<Box<dyn VectorStore>> {
    create_vectorstore_with_mode(config, store_path, false)
}

pub fn create_vectorstore_readonly(
    config: &Config,
    store_path: &Path,
) -> Result<Box<dyn VectorStore>> {
    create_vectorstore_with_mode(config, store_path, true)
}

pub fn create_vectorstore_readonly_with_dimension(
    config: &Config,
    store_path: &Path,
    dimension: usize,
) -> Result<Box<dyn VectorStore>> {
    match config.vectorstore.id.as_str() {
        "lancedb" => {
            let mut indexing =
                lancedb_store::IndexingConfig::from_options(Some(&config.vectorstore.options))?;
            indexing.bm25_inverted_index = indexing.bm25_inverted_index && config.bm25.enabled;
            indexing.bm25_language = config.bm25.language.clone();
            if dimension == crate::config::SPARSE_ONLY_DIMENSION {
                indexing.build_ann_index = false;
            }
            Ok(Box::new(lancedb_store::LanceDbStore::open_readonly(
                store_path, dimension, indexing,
            )?))
        }
        other => Err(MinSyncError::Config(format!(
            "unknown vectorstore id: {other}"
        ))),
    }
}

fn create_vectorstore_with_mode(
    config: &Config,
    store_path: &Path,
    read_only: bool,
) -> Result<Box<dyn VectorStore>> {
    match config.vectorstore.id.as_str() {
        "lancedb" => {
            let options = Some(&config.vectorstore.options);
            let mut indexing = lancedb_store::IndexingConfig::from_options(options)?;
            indexing.bm25_inverted_index = indexing.bm25_inverted_index && config.bm25.enabled;
            indexing.bm25_language = config.bm25.language.clone();
            let dimension = if config.is_sparse_only() {
                indexing.build_ann_index = false;
                crate::config::SPARSE_ONLY_DIMENSION
            } else {
                lancedb_store::LanceDbStore::dimension_from_options(options)?
            };
            let store = if read_only {
                lancedb_store::LanceDbStore::open_readonly(store_path, dimension, indexing)?
            } else {
                lancedb_store::LanceDbStore::open_with_indexing(store_path, dimension, indexing)?
            };
            Ok(Box::new(store))
        }
        other => Err(MinSyncError::Config(format!(
            "unknown vectorstore id: {other}"
        ))),
    }
}

#[cfg(test)]
mod factory_tests {
    use super::*;
    use crate::config::Config;

    #[test]
    fn test_create_vectorstore_lancedb() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let mut config = Config::default_for("12345678-1234-4234-9234-123456789abc");
        config.vectorstore.id = "lancedb".to_string();
        let mut table = toml::value::Table::new();
        table.insert("dimension".into(), toml::Value::Integer(4));
        config.vectorstore.options = toml::Value::Table(table);
        let store = create_vectorstore(&config, dir.path()).expect("create lancedb store");
        assert_eq!(store.doc_count(), 0);
    }

    #[test]
    fn test_create_vectorstore_sparse_only_ignores_dimension_and_skips_ann() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let mut config = Config::default_for("12345678-1234-4234-9234-123456789abc");
        config.embedder.id = "none".to_string();
        let mut table = toml::value::Table::new();
        table.insert("dimension".into(), toml::Value::Integer(1024));
        table.insert("index_build_threshold".into(), toml::Value::Integer(1));
        config.vectorstore.options = toml::Value::Table(table);

        let mut store = create_vectorstore(&config, dir.path()).expect("create store");
        let docs: Vec<Document> = (0..4)
            .map(|i| Document {
                id: format!("id-{i}"),
                embedding: vec![0.0; crate::config::SPARSE_ONLY_DIMENSION],
                text: format!("lexical row {i}"),
                source_id: "s".to_string(),
                path: format!("{i}.txt"),
                chunk_schema_id: "recursive".to_string(),
                chunk_type: "text".to_string(),
                heading_path: String::new(),
                content_hash: format!("h{i}"),
                seen_token: "t".to_string(),
            })
            .collect();
        store.upsert(&docs).expect("upsert placeholder vectors");
        store.flush().expect("flush must not build an ANN index");

        let state = store.index_state().expect("state").expect("lancedb state");
        assert!(!state.ann_indexed);
        assert_eq!(store.doc_count(), 4);
    }

    #[test]
    fn test_create_vectorstore_unknown() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let mut config = Config::default_for("12345678-1234-4234-9234-123456789abc");
        config.vectorstore.id = "bogus".to_string();
        let result = create_vectorstore(&config, dir.path());
        assert!(matches!(result, Err(MinSyncError::Config(_))));
    }
}
