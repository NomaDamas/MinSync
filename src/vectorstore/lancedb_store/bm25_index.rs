use crate::error::Result;
use std::path::{Path, PathBuf};

pub(super) const FILE_NAME: &str = "bm25-index.inv";

pub(super) const DEFAULT_MIN_ROWS: usize = 64;

pub(super) fn index_path(store_dir: &Path) -> PathBuf {
    store_dir.join(FILE_NAME)
}

pub(super) fn cleanup_interrupted_builds(store_dir: &Path) -> Result<()> {
    for entry in std::fs::read_dir(store_dir)? {
        let entry = entry?;
        if entry
            .file_name()
            .to_string_lossy()
            .starts_with(".minsync-bm25-index-")
            && entry.file_type()?.is_file()
        {
            std::fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}

pub(super) fn remove(store_dir: &Path) -> Result<()> {
    match std::fs::remove_file(index_path(store_dir)) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}
