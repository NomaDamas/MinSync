//! Config data model and defaults.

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
    /// How audio and video files are cut into windows (only used with a multimodal embedder).
    /// Left out of `config.toml` while it is the default.
    #[serde(default, skip_serializing_if = "is_default_media")]
    pub media: crate::media::MediaConfig,
}

fn is_default_media(media: &crate::media::MediaConfig) -> bool {
    *media == crate::media::MediaConfig::default()
}

/// Default for [`SyncConfig::checkpoint_every_files`].
pub const DEFAULT_CHECKPOINT_EVERY_FILES: usize = 50;

/// Default for [`SyncConfig::batch_files`].
pub const DEFAULT_BATCH_FILES: usize = 25;

/// Default maximum size of a file read for indexing (64 MiB).
pub const DEFAULT_MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Knobs for the sync loop itself.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SyncConfig {
    /// Every N processed files a running sync checkpoints: it flushes its
    /// resume log, compacts fragments and prunes old versions, so a sync
    /// killed mid-way (timeout, crash) neither loses its progress nor leaves
    /// a store that is slower to reopen.
    #[serde(default = "default_checkpoint_every_files")]
    pub checkpoint_every_files: usize,
    /// Files written to the vector store per commit. Each LanceDB commit
    /// costs about the same regardless of row count, so larger batches are
    /// faster; the price is that a crash redoes at most this many files.
    #[serde(default = "default_batch_files")]
    pub batch_files: usize,
    /// `skip` (default) isolates a failing file: it is recorded in the
    /// result and the rest of the sync proceeds. `fail` aborts on the first
    /// failure.
    #[serde(default)]
    pub on_file_error: OnFileError,
    /// Maximum bytes read or hashed per file. Zero disables the limit.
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

/// What a sync does when one file fails to read, chunk, embed or store.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum OnFileError {
    /// Record the failure in `SyncResult.files_failed` and keep going.
    #[default]
    Skip,
    /// Abort the whole sync on the first failure.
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
    /// Start every chunk with a line naming its source path and the Markdown
    /// heading trail it sits under (`docs/guide.md > Install > macOS`). The
    /// line is part of the chunk text, so the stored row, the dense embedder
    /// and the sparse encoder all read it; its room is reserved out of
    /// `max_chunk_size`. `init` turns it on for new workspaces; a file without
    /// the key means off, and off is omitted from the file, so configs written
    /// before the option existed and their run fingerprints stay unchanged.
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
    /// Native embedder only: deadline in seconds for a single forward pass
    /// (one batch). Defaults to `timeout_seconds`, but at least 900 on CPU,
    /// where a pass is slow rather than stuck.
    #[serde(default)]
    pub per_batch_timeout_seconds: Option<u64>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub query_prefix: Option<String>,
    #[serde(default)]
    pub passage_prefix: Option<String>,
    /// Ask TEI-compatible servers to truncate inputs at the model context.
    /// Keep disabled by default so oversized content is surfaced explicitly.
    #[serde(default)]
    pub truncate: bool,
    /// Native embedder device: `auto`, `cpu`, `metal`, or `cuda`.
    /// Ignored by `openai:` / `tei:` providers.
    #[serde(default)]
    pub device: Option<String>,
    /// Native embedder dtype: `auto`, `f32`, `f16`, or `bf16`. `auto` (the
    /// default) is `f16` on Metal and `f32` elsewhere.
    /// Ignored by `openai:` / `tei:` providers.
    #[serde(default)]
    pub dtype: Option<String>,
    /// Native attention implementation: `auto` (default), `eager`, `tiled`, or
    /// `fused`. `auto` uses the device's fused kernel (Metal SDPA, CPU flash
    /// attention) and otherwise tiles the score matrix, which bounds memory.
    /// `eager` is the reference implementation. Ignored by `openai:` / `tei:`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention: Option<String>,
    /// Model context length in tokens. The native embedder truncates at it
    /// with its own tokenizer (default 2048). For `openai:` / `tei:` inputs are
    /// cut below it before sending, using a conservative per-character estimate;
    /// unset, a documented default is used for well-known models and 8192 is
    /// assumed for unknown ones.
    #[serde(default)]
    pub max_length: Option<usize>,
    /// `native-multimodal:` only: the towers to serve, from `text`, `image`, `video` and `audio`
    /// (default: all four). Leave `audio` and `video` out to keep audio and video files out of the
    /// index and the audio tower out of memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Vec<String>>,
    /// Native embedder only: cap on padded tokens (`inputs x longest input`)
    /// in one forward pass. Keeps a single pass short enough to finish well
    /// inside `per_batch_timeout_seconds` on a loaded machine. Defaults to
    /// 4096; an input longer than the cap is still embedded alone.
    #[serde(default)]
    pub max_batch_tokens: Option<usize>,
    /// Directory for cached native model files. Ignored by `openai:` / `tei:`.
    #[serde(default)]
    pub model_cache_dir: Option<String>,
}

/// Default sparse (SPLADE) encoder: in-process KURE-Sparse-nano on candle.
pub const DEFAULT_SPARSE_ID: &str = "native:nlpai-lab/KURE-Sparse-nano";

/// Reserved sparse id that disables SPLADE encoding (zero ML inference when
/// combined with `--embedder none` — pure BM25 mode for low-spec PCs).
pub const NONE_SPARSE_ID: &str = "none";

/// BM25 lexical index settings. Built as an on-disk compressed inverted index
/// (`bm25-index.inv`) alongside LanceDB with zero ML model dependencies.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Bm25Config {
    /// Whether the on-disk BM25 inverted index is built during `sync` / `optimize`.
    #[serde(default = "bool_true")]
    pub enabled: bool,
    /// Tokenizer preset: `multilingual` (default: EN/KO/JA/ZH/AR), `simple`,
    /// `ko`, `ja`, `zh`, or `ar`.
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

/// The model's query / document markers (`[Q] ` / `[D] `): the checkpoint was
/// trained with them as dedicated tokens and masks them out of the output.
pub const DEFAULT_SPARSE_QUERY_PREFIX: &str = "[Q] ";
pub const DEFAULT_SPARSE_PASSAGE_PREFIX: &str = "[D] ";

/// Default context for the sparse encoder, in tokens. The model supports
/// 8192; chunks are far shorter, and the cap bounds activation memory.
pub const DEFAULT_SPARSE_MAX_LENGTH: usize = 2048;

/// Learned sparse (SPLADE) encoder settings. Same provider scheme as
/// [`EmbedderConfig`]: `native:` runs in-process (or through a running
/// `minsync serve`), `tei:` calls a Text Embeddings Inference `/embed_sparse`
/// endpoint.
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
    /// Native only: deadline in seconds for one forward pass; at least 900 on CPU.
    #[serde(default)]
    pub per_batch_timeout_seconds: Option<u64>,
    /// Remote (`tei:`) endpoint, e.g. `http://localhost:8081`.
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default = "default_sparse_query_prefix")]
    pub query_prefix: Option<String>,
    #[serde(default = "default_sparse_passage_prefix")]
    pub passage_prefix: Option<String>,
    /// Native device: `auto`, `cpu`, `metal`, or `cuda`.
    #[serde(default)]
    pub device: Option<String>,
    /// Native dtype: `auto`, `f32`, `f16`, or `bf16`. `auto` is `f32` on every
    /// device: half precision is no faster for this model and changes which
    /// terms clear the SPLADE threshold.
    #[serde(default)]
    pub dtype: Option<String>,
    /// Context length in tokens (default [`DEFAULT_SPARSE_MAX_LENGTH`]).
    #[serde(default)]
    pub max_length: Option<usize>,
    /// Native: cap on padded tokens (`inputs x longest input`) per forward pass.
    #[serde(default)]
    pub max_batch_tokens: Option<usize>,
    /// Directory for cached native model files.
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

/// Default embedder: in-process Qwen3 (candle), so a fresh index
/// works with no API key, TEI server, or Hugging Face gate.
pub const DEFAULT_EMBEDDER_ID: &str = "native:Qwen/Qwen3-Embedding-0.6B";

/// Chunker `init` picks when `--chunker` is not given.
pub const DEFAULT_CHUNKER_ID: &str = "line-cdc";

/// Reserved embedder id for sparse-only workspaces: no dense model, no API
/// key, no ANN index. `sync` writes chunks with a placeholder vector and
/// queries default to `--mode sparse`; `vector` and `hybrid` queries are
/// rejected.
pub const NONE_EMBEDDER_ID: &str = "none";

/// Width of the placeholder vector stored for each chunk when the embedder
/// is [`NONE_EMBEDDER_ID`]. The LanceDB schema requires a vector column; a
/// single float is the smallest valid one.
pub const SPARSE_ONLY_DIMENSION: usize = 1;

/// Local TEI EmbeddingGemma id. `minsync init --embedder` of this value
/// still writes the Gemma retrieval prefixes and dimension 768.
pub const EMBEDDINGGEMMA_ID: &str = "tei:google/embeddinggemma-300m";

/// EmbeddingGemma retrieval prompt for queries (see the model card).
pub const EMBEDDINGGEMMA_QUERY_PREFIX: &str = "task: search result | query: ";

/// EmbeddingGemma retrieval prompt for documents without a title.
pub const EMBEDDINGGEMMA_PASSAGE_PREFIX: &str = "title: none | text: ";

/// In-process EmbeddingGemma 2 (candle). Same retrieval prompts and 768
/// dimensions as EmbeddingGemma 1; runs on its own text tower, see
/// [`crate::embedder::native`]. `native-multimodal:` runs the full
/// multimodal engine (text + image towers) through [`crate::embedder::multimodal`].
pub const EMBEDDINGGEMMA2_ID: &str = "native:google/embeddinggemma-2";

/// Multimodal (text + image) EmbeddingGemma 2: images embed through the
/// vision tower into the same 768-dimension space as text. Same retrieval
/// prompts as [`EMBEDDINGGEMMA2_ID`].
pub const EMBEDDINGGEMMA2_MULTIMODAL_ID: &str = "native-multimodal:google/embeddinggemma-2";

/// True when the embedder id names any EmbeddingGemma checkpoint (the
/// retrieval prompts of [`EMBEDDINGGEMMA_QUERY_PREFIX`] /
/// [`EMBEDDINGGEMMA_PASSAGE_PREFIX`] apply).
pub fn is_embeddinggemma_id(embedder_id: &str) -> bool {
    embedder_id == EMBEDDINGGEMMA_ID
        || embedder_id == EMBEDDINGGEMMA2_ID
        || embedder_id == EMBEDDINGGEMMA2_MULTIMODAL_ID
}

/// The model id an embedder id names, with every provider prefix stripped
/// (`native:`, `native-multimodal:`, `tei:`, `openai:`).
pub fn model_of_embedder_id(embedder_id: &str) -> &str {
    for prefix in ["native-multimodal:", "native:", "tei:", "openai:"] {
        if let Some(model) = embedder_id.strip_prefix(prefix) {
            return model;
        }
    }
    embedder_id
}

/// True for the embedder ids trained with the EmbeddingGemma retrieval prompts
/// ([`EMBEDDINGGEMMA_QUERY_PREFIX`], [`EMBEDDINGGEMMA_PASSAGE_PREFIX`]).
pub fn uses_embeddinggemma_prompts(embedder_id: &str) -> bool {
    is_embeddinggemma_id(embedder_id)
}

/// Known embedding output dimension for embedder ids MinSync recognizes.
/// Unknown models return `None`; set `[vectorstore.options].dimension`
/// manually for those.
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

/// For `vectorstore.id = "lancedb"`, `options.dimension` sets the embedding
/// dimension (default 1024 for `native:Qwen/Qwen3-Embedding-0.6B`).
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
    /// True when this workspace has no dense embedder (`embedder.id =
    /// "none"`): it indexes and searches with sparse and/or BM25 only.
    pub fn is_sparse_only(&self) -> bool {
        self.embedder.id == NONE_EMBEDDER_ID
    }

    /// True when the workspace has disabled SPLADE (`sparse.id = "none"`).
    pub fn is_sparse_disabled(&self) -> bool {
        self.sparse.id == NONE_SPARSE_ID
    }

    /// True when the workspace has neither a dense embedder nor a SPLADE
    /// encoder (`embedder.id = "none"` and `sparse.id = "none"`): pure BM25.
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
                // What `init` starts a workspace with. `ChunkerOptions::default()`
                // stays off: it is also what a file that lacks the key (every
                // config written before heading context existed) means, and
                // reading those as on would change every chunk id.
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
