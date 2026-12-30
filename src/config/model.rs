use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Config {
    pub version: u32,
    pub source_id: String,
    pub collection: CollectionConfig,
    pub chunker: ChunkerConfig,
    pub embedder: EmbedderConfig,
    pub vectorstore: VectorStoreConfig,
    #[serde(default)]
    pub sparse: SparseConfig,
    #[serde(default)]
    pub bm25: Bm25Config,
    #[serde(default)]
    pub normalize: NormalizeConfig,
    #[serde(default)]
    pub sync: SyncConfig,
    #[serde(default, skip_serializing_if = "is_default_media")]
    pub media: crate::media::MediaConfig,
}

fn is_default_media(media: &crate::media::MediaConfig) -> bool {
    *media == crate::media::MediaConfig::default()
}

pub const DEFAULT_CHECKPOINT_EVERY_FILES: usize = 50;

pub const DEFAULT_BATCH_FILES: usize = 25;

pub const DEFAULT_MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SyncConfig {
    #[serde(default = "default_checkpoint_every_files")]
    pub checkpoint_every_files: usize,
    #[serde(default = "default_batch_files")]
    pub batch_files: usize,
    #[serde(default)]
    pub on_file_error: OnFileError,
    #[serde(default = "default_max_file_bytes")]
    pub max_file_bytes: u64,
}

fn default_checkpoint_every_files() -> usize {
    DEFAULT_CHECKPOINT_EVERY_FILES
}

fn default_batch_files() -> usize {
    DEFAULT_BATCH_FILES
}

fn default_max_file_bytes() -> u64 {
    DEFAULT_MAX_FILE_BYTES
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum OnFileError {
    #[default]
    Skip,
    Fail,
}

impl Default for SyncConfig {
    fn default() -> Self {
        Self {
            checkpoint_every_files: DEFAULT_CHECKPOINT_EVERY_FILES,
            batch_files: DEFAULT_BATCH_FILES,
            on_file_error: OnFileError::default(),
            max_file_bytes: default_max_file_bytes(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CollectionConfig {
    pub name: String,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChunkerConfig {
    pub id: String,
    #[serde(default)]
    pub options: ChunkerOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChunkerOptions {
    #[serde(default = "default_max_chunk_size")]
    pub max_chunk_size: usize,
    #[serde(default = "default_delimiters")]
    pub delimiters: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub heading_context: bool,
}

fn default_max_chunk_size() -> usize {
    4096
}

fn default_delimiters() -> String {
    "\n.?!".to_string()
}

impl Default for ChunkerOptions {
    fn default() -> Self {
        Self {
            max_chunk_size: default_max_chunk_size(),
            delimiters: default_delimiters(),
            heading_context: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EmbedderConfig {
    pub id: String,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    #[serde(default = "default_max_concurrent")]
    pub max_concurrent: usize,
    #[serde(default = "default_max_retries")]
    pub max_retries: usize,
    #[serde(default = "default_timeout_seconds")]
    pub timeout_seconds: u64,
    #[serde(default)]
    pub per_batch_timeout_seconds: Option<u64>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub query_prefix: Option<String>,
    #[serde(default)]
    pub passage_prefix: Option<String>,
    #[serde(default)]
    pub truncate: bool,
    #[serde(default)]
    pub device: Option<String>,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention: Option<String>,
    #[serde(default)]
    pub max_length: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Vec<String>>,
    #[serde(default)]
    pub max_batch_tokens: Option<usize>,
    #[serde(default)]
    pub model_cache_dir: Option<String>,
}

pub const DEFAULT_SPARSE_ID: &str = "native:nlpai-lab/KURE-Sparse-nano";

pub const NONE_SPARSE_ID: &str = "none";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Bm25Config {
    #[serde(default = "bool_true")]
    pub enabled: bool,
    #[serde(default = "default_bm25_language")]
    pub language: String,
}

fn default_bm25_language() -> String {
    crate::bm25::tokenizer::DEFAULT_LANGUAGE.to_string()
}

impl Default for Bm25Config {
    fn default() -> Self {
        Self {
            enabled: true,
            language: default_bm25_language(),
        }
    }
}

pub const DEFAULT_SPARSE_QUERY_PREFIX: &str = "[Q] ";
pub const DEFAULT_SPARSE_PASSAGE_PREFIX: &str = "[D] ";

pub const DEFAULT_SPARSE_MAX_LENGTH: usize = 2048;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SparseConfig {
    #[serde(default = "default_sparse_id")]
    pub id: String,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    #[serde(default = "default_max_retries")]
    pub max_retries: usize,
    #[serde(default = "default_timeout_seconds")]
    pub timeout_seconds: u64,
    #[serde(default)]
    pub per_batch_timeout_seconds: Option<u64>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default = "default_sparse_query_prefix")]
    pub query_prefix: Option<String>,
    #[serde(default = "default_sparse_passage_prefix")]
    pub passage_prefix: Option<String>,
    #[serde(default)]
    pub device: Option<String>,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default)]
    pub max_length: Option<usize>,
    #[serde(default)]
    pub max_batch_tokens: Option<usize>,
    #[serde(default)]
    pub model_cache_dir: Option<String>,
}

fn default_sparse_id() -> String {
    DEFAULT_SPARSE_ID.to_string()
}

fn default_sparse_query_prefix() -> Option<String> {
    Some(DEFAULT_SPARSE_QUERY_PREFIX.to_string())
}

fn default_sparse_passage_prefix() -> Option<String> {
    Some(DEFAULT_SPARSE_PASSAGE_PREFIX.to_string())
}

impl Default for SparseConfig {
    fn default() -> Self {
        Self {
            id: default_sparse_id(),
            batch_size: default_batch_size(),
            max_retries: default_max_retries(),
            timeout_seconds: default_timeout_seconds(),
            per_batch_timeout_seconds: None,
            base_url: None,
            query_prefix: default_sparse_query_prefix(),
            passage_prefix: default_sparse_passage_prefix(),
            device: None,
            dtype: None,
            max_length: None,
            max_batch_tokens: None,
            model_cache_dir: None,
        }
    }
}

fn default_batch_size() -> usize {
    64
}

fn default_max_concurrent() -> usize {
    1
}

fn default_max_retries() -> usize {
    3
}

fn default_timeout_seconds() -> u64 {
    60
}

pub const DEFAULT_EMBEDDER_ID: &str = "native:Qwen/Qwen3-Embedding-0.6B";

pub const DEFAULT_CHUNKER_ID: &str = "line-cdc";

pub const NONE_EMBEDDER_ID: &str = "none";

pub const SPARSE_ONLY_DIMENSION: usize = 1;

pub const EMBEDDINGGEMMA_ID: &str = "tei:google/embeddinggemma-300m";

pub const EMBEDDINGGEMMA_QUERY_PREFIX: &str = "task: search result | query: ";

pub const EMBEDDINGGEMMA_PASSAGE_PREFIX: &str = "title: none | text: ";

pub const EMBEDDINGGEMMA2_ID: &str = "native:google/embeddinggemma-2";

pub const EMBEDDINGGEMMA2_MULTIMODAL_ID: &str = "native-multimodal:google/embeddinggemma-2";

pub fn is_embeddinggemma_id(embedder_id: &str) -> bool {
    embedder_id == EMBEDDINGGEMMA_ID
        || embedder_id == EMBEDDINGGEMMA2_ID
        || embedder_id == EMBEDDINGGEMMA2_MULTIMODAL_ID
}

pub fn model_of_embedder_id(embedder_id: &str) -> &str {
    for prefix in ["native-multimodal:", "native:", "tei:", "openai:"] {
        if let Some(model) = embedder_id.strip_prefix(prefix) {
            return model;
        }
    }
    embedder_id
}

pub fn uses_embeddinggemma_prompts(embedder_id: &str) -> bool {
    is_embeddinggemma_id(embedder_id)
}

pub fn known_embedding_dimension(embedder_id: &str) -> Option<usize> {
    match embedder_id {
        NONE_EMBEDDER_ID => Some(SPARSE_ONLY_DIMENSION),
        "native:Qwen/Qwen3-Embedding-0.6B" => Some(1024),
        "tei:google/embeddinggemma-300m" | EMBEDDINGGEMMA2_ID | EMBEDDINGGEMMA2_MULTIMODAL_ID => {
            Some(768)
        }
        "openai:text-embedding-3-small" | "openai:text-embedding-ada-002" => Some(1536),
        "openai:text-embedding-3-large" => Some(3072),
        "tei:intfloat/multilingual-e5-small" => Some(384),
        "tei:BAAI/bge-m3" => Some(1024),
        _ => None,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VectorStoreConfig {
    pub id: String,
    #[serde(default = "default_vectorstore_options")]
    pub options: toml::Value,
}

fn default_vectorstore_options() -> toml::Value {
    toml::Value::Table(toml::map::Map::new())
}

fn default_lancedb_options() -> toml::Value {
    let mut table = toml::map::Map::new();
    table.insert("dimension".to_string(), toml::Value::Integer(1024));
    toml::Value::Table(table)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NormalizeConfig {
    #[serde(default = "bool_true")]
    pub strip_trailing_whitespace: bool,
    #[serde(default = "bool_true")]
    pub normalize_newlines: bool,
    #[serde(default)]
    pub collapse_whitespace: bool,
    #[serde(default)]
    pub strip_frontmatter: bool,
}

fn bool_true() -> bool {
    true
}

impl Default for NormalizeConfig {
    fn default() -> Self {
        Self {
            strip_trailing_whitespace: true,
            normalize_newlines: true,
            collapse_whitespace: false,
            strip_frontmatter: false,
        }
    }
}

impl Config {
    pub fn is_sparse_only(&self) -> bool {
        self.embedder.id == NONE_EMBEDDER_ID
    }

    pub fn is_sparse_disabled(&self) -> bool {
        self.sparse.id == NONE_SPARSE_ID
    }

    pub fn is_bm25_only(&self) -> bool {
        self.is_sparse_only() && self.is_sparse_disabled()
    }

    pub fn default_for(source_id: &str) -> Self {
        let prefix: String = source_id.chars().take(8).collect();

        Self {
            version: 1,
            source_id: source_id.to_string(),
            collection: CollectionConfig {
                name: format!("minsync_{prefix}"),
                path: "store".to_string(),
            },
            chunker: ChunkerConfig {
                id: DEFAULT_CHUNKER_ID.to_string(),
                options: ChunkerOptions {
                    heading_context: true,
                    ..ChunkerOptions::default()
                },
            },
            embedder: EmbedderConfig {
                id: DEFAULT_EMBEDDER_ID.to_string(),
                batch_size: default_batch_size(),
                max_concurrent: default_max_concurrent(),
                max_retries: default_max_retries(),
                timeout_seconds: default_timeout_seconds(),
                per_batch_timeout_seconds: None,
                base_url: None,
                query_prefix: None,
                passage_prefix: None,
                truncate: false,
                device: None,
                dtype: None,
                attention: None,
                max_length: None,
                max_batch_tokens: None,
                modalities: None,
                model_cache_dir: None,
            },
            vectorstore: VectorStoreConfig {
                id: "lancedb".to_string(),
                options: default_lancedb_options(),
            },
            sparse: SparseConfig::default(),
            bm25: Bm25Config::default(),
            normalize: NormalizeConfig::default(),
            sync: SyncConfig::default(),
            media: crate::media::MediaConfig::default(),
        }
    }
}
