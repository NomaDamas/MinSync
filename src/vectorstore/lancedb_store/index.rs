use super::{to_store_error, BM25_TOKENS_COLUMN, DISTANCE_TYPE, VECTOR_COLUMN};
use crate::error::{MinSyncError, Result};
use crate::hardware::Hardware;
use lancedb::index::scalar::{BTreeIndexBuilder, FtsIndexBuilder};
use lancedb::index::vector::IvfHnswSqIndexBuilder;
use lancedb::index::Index;
use lancedb::table::{CompactionOptions, OptimizeAction, OptimizeOptions};
use lancedb::Table;

pub(super) const DEFAULT_INDEX_BUILD_THRESHOLD: usize = 256;
pub(super) const DEFAULT_INDEX_OPTIMIZE_DELTA_THRESHOLD: usize = 10_000;
pub(super) const DEFAULT_COMPACT_FRAGMENT_THRESHOLD: usize = 16;
pub(super) const DEFAULT_COMPACT_TARGET_ROWS: usize = 16_384;
pub(super) const DEFAULT_BM25_FTS_MEMORY_LIMIT_MB: u64 = 256;
pub(super) const DEFAULT_BM25_FTS_NUM_WORKERS: usize = 2;
pub(super) const DEFAULT_BM25_FTS_MAX_SEGMENTS: u32 = 32;
pub(super) const DEFAULT_CHECKPOINT_SCALAR_UNINDEXED_THRESHOLD: usize = 25_000;
pub(super) const DEFAULT_CHECKPOINT_BM25_UNINDEXED_THRESHOLD: usize = 16_384;

const SCALAR_INDEX_COLUMNS: &[&str] = &["id", "path"];

#[derive(Debug, Clone)]
pub struct IndexingConfig {
    pub index_build_threshold: usize,
    pub index_optimize_delta_threshold: usize,
    pub compact_fragment_threshold: usize,
    pub compact_target_rows: usize,
    pub build_ann_index: bool,
    pub sparse_inverted_index: bool,
    pub sparse_index_min_rows: usize,
    pub sparse_index_memory_postings: usize,
    pub bm25_inverted_index: bool,
    pub bm25_index_min_rows: usize,
    pub bm25_language: String,
}

impl Default for IndexingConfig {
    fn default() -> Self {
        Self {
            index_build_threshold: DEFAULT_INDEX_BUILD_THRESHOLD,
            index_optimize_delta_threshold: DEFAULT_INDEX_OPTIMIZE_DELTA_THRESHOLD,
            compact_fragment_threshold: DEFAULT_COMPACT_FRAGMENT_THRESHOLD,
            compact_target_rows: DEFAULT_COMPACT_TARGET_ROWS,
            build_ann_index: true,
            sparse_inverted_index: true,
            sparse_index_min_rows: super::sparse_index::DEFAULT_MIN_ROWS,
            sparse_index_memory_postings: Hardware::probe().sparse_index_memory_postings(),
            bm25_inverted_index: true,
            bm25_index_min_rows: super::bm25_index::DEFAULT_MIN_ROWS,
            bm25_language: crate::bm25::tokenizer::DEFAULT_LANGUAGE.to_string(),
        }
    }
}

impl IndexingConfig {
    pub fn from_options(options: Option<&toml::Value>) -> Result<Self> {
        let mut config = Self::default();
        let Some(options) = options else {
            return Ok(config);
        };
        if let Some(value) = options.get("index_build_threshold") {
            config.index_build_threshold = parse_positive_usize(value, "index_build_threshold")?;
        }
        if let Some(value) = options.get("index_optimize_delta_threshold") {
            config.index_optimize_delta_threshold =
                parse_positive_usize(value, "index_optimize_delta_threshold")?;
        }
        if let Some(value) = options.get("compact_fragment_threshold") {
            config.compact_fragment_threshold =
                parse_positive_usize(value, "compact_fragment_threshold")?;
        }
        if let Some(value) = options.get("compact_target_rows") {
            config.compact_target_rows = parse_positive_usize(value, "compact_target_rows")?;
        }
        if let Some(value) = options.get("sparse_inverted_index") {
            config.sparse_inverted_index = value.as_bool().ok_or_else(|| {
                MinSyncError::Config(
                    "vectorstore.options.sparse_inverted_index must be a boolean".into(),
                )
            })?;
        }
        if let Some(value) = options.get("sparse_index_min_rows") {
            config.sparse_index_min_rows = parse_positive_usize(value, "sparse_index_min_rows")?;
        }
        if let Some(value) = options.get("sparse_index_memory_postings") {
            config.sparse_index_memory_postings =
                parse_positive_usize(value, "sparse_index_memory_postings")?;
        }
        if let Some(value) = options.get("bm25_inverted_index") {
            config.bm25_inverted_index = value.as_bool().ok_or_else(|| {
                MinSyncError::Config(
                    "vectorstore.options.bm25_inverted_index must be a boolean".into(),
                )
            })?;
        }
        if let Some(value) = options.get("bm25_index_min_rows") {
            config.bm25_index_min_rows = parse_positive_usize(value, "bm25_index_min_rows")?;
        }
        Ok(config)
    }
}

fn parse_positive_usize(value: &toml::Value, key: &str) -> Result<usize> {
    let integer = value.as_integer().ok_or_else(|| {
        MinSyncError::Config(format!("vectorstore.options.{key} must be an integer"))
    })?;
    let parsed = usize::try_from(integer)
        .map_err(|_| MinSyncError::Config(format!("vectorstore.options.{key} must be positive")))?;
    if parsed == 0 {
        return Err(MinSyncError::Config(format!(
            "vectorstore.options.{key} must be greater than 0"
        )));
    }
    Ok(parsed)
}

pub(super) async fn maintain_scalar_indexes(table: &Table, min_unindexed: usize) -> Result<()> {
    let threshold = min_unindexed.max(1);
    if threshold > 1 && table.count_rows(None).await.map_err(to_store_error)? < threshold {
        return Ok(());
    }
    let indices = table.list_indices().await.map_err(to_store_error)?;
    let mut names = Vec::new();
    for column in SCALAR_INDEX_COLUMNS {
        match indices
            .iter()
            .find(|index| index.columns.iter().any(|c| c == column))
        {
            Some(index) => names.push(index.name.clone()),
            None => {
                table
                    .create_index(&[*column], Index::BTree(BTreeIndexBuilder::default()))
                    .execute()
                    .await
                    .map_err(to_store_error)?;
            }
        }
    }
    let mut stale = Vec::new();
    for name in names {
        let unindexed = table
            .index_stats(&name)
            .await
            .map_err(to_store_error)?
            .map(|stats| stats.num_unindexed_rows)
            .unwrap_or(0);
        if unindexed >= threshold {
            stale.push(name);
        }
    }
    if !stale.is_empty() {
        let mut options = OptimizeOptions::default();
        options.index_names = Some(stale);
        table
            .optimize(OptimizeAction::Index(options))
            .await
            .map_err(to_store_error)?;
    }
    Ok(())
}

pub(super) fn compaction_options(target_rows: usize) -> CompactionOptions {
    let hw = Hardware::probe();
    CompactionOptions {
        target_rows_per_fragment: target_rows,
        num_threads: hw.compaction_num_threads(),
        ..CompactionOptions::default()
    }
}

pub(super) async fn needs_compaction(table: &Table, threshold: usize) -> Result<bool> {
    let stats = table.stats().await.map_err(to_store_error)?.fragment_stats;
    Ok(stats.num_small_fragments >= threshold)
}

pub(super) async fn compact_if_fragmented(
    table: &Table,
    threshold: usize,
    target_rows: usize,
) -> Result<bool> {
    if !needs_compaction(table, threshold).await? {
        return Ok(false);
    }
    table
        .optimize(OptimizeAction::Compact {
            options: compaction_options(target_rows),
            remap_options: None,
        })
        .await
        .map_err(to_store_error)?;
    Ok(true)
}

pub(super) async fn maintain_index(table: &Table, indexing: &IndexingConfig) -> Result<()> {
    maintain_index_with_delta(table, indexing, indexing.index_optimize_delta_threshold).await
}

pub(super) async fn maintain_index_for_optimize(
    table: &Table,
    indexing: &IndexingConfig,
) -> Result<()> {
    maintain_index_with_delta(table, indexing, 1).await
}

async fn maintain_index_with_delta(
    table: &Table,
    indexing: &IndexingConfig,
    min_unindexed: usize,
) -> Result<()> {
    let indices = table.list_indices().await.map_err(to_store_error)?;

    if !indexing.build_ann_index {
        return Ok(());
    }

    let existing = indices
        .into_iter()
        .find(|index| index.columns.iter().any(|column| column == VECTOR_COLUMN));

    match existing {
        None => {
            let total_rows = table.count_rows(None).await.map_err(to_store_error)?;
            if total_rows >= indexing.index_build_threshold {
                table
                    .create_index(&[VECTOR_COLUMN], vector_index())
                    .execute()
                    .await
                    .map_err(to_store_error)?;
            }
        }
        Some(index) => {
            let unindexed = table
                .index_stats(&index.name)
                .await
                .map_err(to_store_error)?
                .map(|stats| stats.num_unindexed_rows)
                .unwrap_or(0);
            if unindexed >= min_unindexed.max(1) {
                let mut options = OptimizeOptions::default();
                options.index_names = Some(vec![index.name]);
                table
                    .optimize(OptimizeAction::Index(options))
                    .await
                    .map_err(to_store_error)?;
            }
        }
    }
    Ok(())
}

fn bm25_fts_index() -> Index {
    let hw = Hardware::probe();
    Index::FTS(
        FtsIndexBuilder::default()
            .base_tokenizer("whitespace".to_string())
            .with_position(false)
            .max_token_length(None)
            .lower_case(false)
            .stem(false)
            .remove_stop_words(false)
            .ascii_folding(false)
            .memory_limit_mb(
                hw.bm25_fts_memory_limit_mb()
                    .min(DEFAULT_BM25_FTS_MEMORY_LIMIT_MB),
            )
            .num_workers(hw.bm25_fts_num_workers().min(DEFAULT_BM25_FTS_NUM_WORKERS)),
    )
}

pub(super) async fn drop_bm25_fts_index(table: &Table) -> Result<()> {
    let indices = table.list_indices().await.map_err(to_store_error)?;
    for index in indices.into_iter().filter(|index| {
        index
            .columns
            .iter()
            .any(|column| column == BM25_TOKENS_COLUMN)
    }) {
        table
            .drop_index(&index.name)
            .await
            .map_err(to_store_error)?;
    }
    Ok(())
}

pub(super) async fn maintain_bm25_fts_index(
    table: &Table,
    min_rows: usize,
    min_unindexed: usize,
    force_merge: bool,
) -> Result<bool> {
    let rows = table.count_rows(None).await.map_err(to_store_error)?;
    if rows < min_rows {
        drop_bm25_fts_index(table).await?;
        return Ok(false);
    }
    let indices = table.list_indices().await.map_err(to_store_error)?;
    let existing = indices.into_iter().find(|index| {
        index
            .columns
            .iter()
            .any(|column| column == BM25_TOKENS_COLUMN)
    });
    match existing {
        None => {
            table
                .create_index(&[BM25_TOKENS_COLUMN], bm25_fts_index())
                .execute()
                .await
                .map_err(to_store_error)?;
            Ok(true)
        }
        Some(index) => {
            let stats = table
                .index_stats(&index.name)
                .await
                .map_err(to_store_error)?;
            let unindexed = stats.as_ref().map(|s| s.num_unindexed_rows).unwrap_or(0);
            let segments = stats.and_then(|s| s.num_indices).unwrap_or(1);
            let threshold = min_unindexed.max(1);
            if force_merge && (unindexed > 0 || segments > 1) {
                let mut options = OptimizeOptions::merge(segments as usize);
                options.index_names = Some(vec![index.name]);
                table
                    .optimize(OptimizeAction::Index(options))
                    .await
                    .map_err(to_store_error)?;
            } else if unindexed >= threshold {
                let mut options = if segments >= DEFAULT_BM25_FTS_MAX_SEGMENTS {
                    OptimizeOptions::merge(segments as usize)
                } else {
                    OptimizeOptions::append()
                };
                options.index_names = Some(vec![index.name]);
                table
                    .optimize(OptimizeAction::Index(options))
                    .await
                    .map_err(to_store_error)?;
            }
            Ok(true)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Bm25FtsInfo {
    pub segments: u32,
    pub indexed_rows: usize,
    pub unindexed_rows: usize,
}

pub(super) async fn bm25_fts_info(table: &Table) -> Result<Option<Bm25FtsInfo>> {
    let indices = table.list_indices().await.map_err(to_store_error)?;
    let Some(index) = indices.into_iter().find(|index| {
        index
            .columns
            .iter()
            .any(|column| column == BM25_TOKENS_COLUMN)
    }) else {
        return Ok(None);
    };
    let stats = table
        .index_stats(&index.name)
        .await
        .map_err(to_store_error)?;
    Ok(stats.map(|s| Bm25FtsInfo {
        segments: s.num_indices.unwrap_or(1),
        indexed_rows: s.num_indexed_rows,
        unindexed_rows: s.num_unindexed_rows,
    }))
}

pub(super) async fn bm25_fts_index_ready(table: &Table) -> Result<bool> {
    Ok(bm25_fts_info(table)
        .await?
        .map(|info| info.indexed_rows > 0 && info.unindexed_rows == 0)
        .unwrap_or(false))
}

fn vector_index() -> Index {
    Index::IvfHnswSq(IvfHnswSqIndexBuilder::default().distance_type(DISTANCE_TYPE))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_indexing_config_from_options() {
        let mut table = toml::value::Table::new();
        table.insert("index_build_threshold".into(), toml::Value::Integer(50));
        table.insert(
            "index_optimize_delta_threshold".into(),
            toml::Value::Integer(2000),
        );
        let config = IndexingConfig::from_options(Some(&toml::Value::Table(table)))
            .expect("parse indexing options");
        assert_eq!(config.index_build_threshold, 50);
        assert_eq!(config.index_optimize_delta_threshold, 2000);

        let defaults = IndexingConfig::from_options(None).expect("defaults");
        assert_eq!(
            defaults.index_build_threshold,
            DEFAULT_INDEX_BUILD_THRESHOLD
        );
        assert_eq!(
            defaults.index_optimize_delta_threshold,
            DEFAULT_INDEX_OPTIMIZE_DELTA_THRESHOLD
        );
    }

    #[test]
    fn test_indexing_config_rejects_zero() {
        let mut table = toml::value::Table::new();
        table.insert("index_build_threshold".into(), toml::Value::Integer(0));
        assert!(IndexingConfig::from_options(Some(&toml::Value::Table(table))).is_err());
    }

    #[test]
    fn test_indexing_config_rejects_non_integer() {
        let mut table = toml::value::Table::new();
        table.insert(
            "index_optimize_delta_threshold".into(),
            toml::Value::String("many".into()),
        );
        assert!(IndexingConfig::from_options(Some(&toml::Value::Table(table))).is_err());
    }

    #[test]
    fn test_indexing_config_rejects_negative() {
        let mut table = toml::value::Table::new();
        table.insert("index_build_threshold".into(), toml::Value::Integer(-5));
        assert!(IndexingConfig::from_options(Some(&toml::Value::Table(table))).is_err());
    }
}
