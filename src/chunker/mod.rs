pub mod cdc;
pub mod chonkie;
pub(crate) mod heading;
pub mod line_cdc;
pub mod recursive;

use crate::error::Result;
use crate::types::Chunk;

pub trait Chunker: Send + Sync {
    fn schema_id(&self) -> &str;
    fn chunk(&self, text: &str, path: &str) -> Result<Vec<Chunk>>;
}

use crate::config::Config;
use crate::error::MinSyncError;

pub(crate) fn is_table_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed.starts_with('|') && count_unescaped_pipes(trimmed) >= 2
}

pub(crate) fn is_table_separator(line: &str) -> bool {
    let trimmed = line.trim();
    let Some(inner) = trimmed.strip_prefix('|').and_then(|s| s.strip_suffix('|')) else {
        return false;
    };
    if inner.is_empty() {
        return false;
    }
    inner.split('|').all(|cell| {
        let cell = cell.trim();
        let dashes = cell
            .strip_prefix(':')
            .unwrap_or(cell)
            .strip_suffix(':')
            .unwrap_or(cell.strip_prefix(':').unwrap_or(cell));
        !dashes.is_empty() && dashes.bytes().all(|byte| byte == b'-')
    })
}

pub(crate) fn min_table_row_budget(budget: usize) -> usize {
    (budget / 4).clamp(1, 32)
}

fn count_unescaped_pipes(text: &str) -> usize {
    let mut count = 0;
    let mut backslashes = 0usize;
    for byte in text.bytes() {
        if byte == b'\\' {
            backslashes += 1;
        } else {
            if byte == b'|' && backslashes.is_multiple_of(2) {
                count += 1;
            }
            backslashes = 0;
        }
    }
    count
}

pub fn create_chunker(config: &Config) -> Result<Box<dyn Chunker>> {
    match config.chunker.id.as_str() {
        "recursive" => Ok(Box::new(recursive::RecursiveChunker::from_config(
            &config.chunker.options,
        ))),
        "chonkie" => Ok(Box::new(chonkie::ChonkieChunker::from_config(
            &config.chunker.options,
        ))),
        "cdc" => Ok(Box::new(cdc::CdcChunker::from_config(
            &config.chunker.options,
        ))),
        "line-cdc" => Ok(Box::new(line_cdc::LineCdcChunker::from_config(config))),
        other => Err(MinSyncError::Config(format!("unknown chunker id: {other}"))),
    }
}

#[cfg(test)]
mod factory_tests {
    use super::*;
    use crate::config::Config;

    fn config_for(id: &str) -> Config {
        let mut config = Config::default_for("12345678-1234-4234-9234-123456789abc");
        config.chunker.id = id.to_string();
        config.chunker.options.heading_context = false;
        config
    }

    #[test]
    fn test_create_chunker_recursive() {
        let chunker = create_chunker(&config_for("recursive")).expect("create recursive chunker");
        assert_eq!(chunker.schema_id(), "recursive");
    }

    #[test]
    fn test_create_chunker_chonkie() {
        let chunker = create_chunker(&config_for("chonkie")).expect("create chonkie chunker");
        assert_eq!(chunker.schema_id(), "chonkie");
    }

    #[test]
    fn test_create_chunker_cdc() {
        let chunker = create_chunker(&config_for("cdc")).expect("create cdc chunker");
        assert_eq!(chunker.schema_id(), "cdc");
    }

    #[test]
    fn test_create_chunker_unknown() {
        let result = create_chunker(&config_for("bogus"));
        assert!(matches!(result, Err(MinSyncError::Config(_))));
    }
}
