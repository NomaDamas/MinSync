use crate::error::Result;
use crate::sparse::inverted::{IndexMeta, InvertedFile};
use crate::vectorstore::Filter;
use std::path::{Path, PathBuf};

pub(super) const FILE_NAME: &str = "sparse-index.inv";

pub(super) const DEFAULT_MIN_ROWS: usize = 2_000;

pub(super) const DEFAULT_MEMORY_POSTINGS: usize = 32_000_000;

pub(super) fn max_candidates(rows: usize) -> usize {
    rows / 4
}

pub(super) fn index_path(store_dir: &Path) -> PathBuf {
    store_dir.join(FILE_NAME)
}

pub(super) fn cleanup_interrupted_builds(store_dir: &Path) -> Result<()> {
    for entry in std::fs::read_dir(store_dir)? {
        let entry = entry?;
        if entry
            .file_name()
            .to_string_lossy()
            .starts_with(".minsync-sparse-index-")
            && entry.file_type()?.is_file()
        {
            std::fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}
pub(super) fn matches_table(file: &IndexMeta, version: u64, timestamp_nanos: u128) -> bool {
    file.table_version == version && file.table_timestamp_nanos == timestamp_nanos
}

pub(super) fn describes(
    file: &IndexMeta,
    model: &str,
    version: u64,
    timestamp_nanos: u128,
) -> bool {
    file.model == model && matches_table(file, version, timestamp_nanos)
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Scope {
    Everything,
    Nothing,
    Unknown,
}

pub(super) fn scope(filter: Option<&Filter>, file: &IndexMeta) -> Scope {
    match filter {
        None => Scope::Everything,
        Some(Filter::Eq(field, value)) if field == "source_id" => {
            if *value == file.source_id {
                Scope::Everything
            } else {
                Scope::Nothing
            }
        }
        Some(Filter::And(filters)) => {
            let mut all = Scope::Everything;
            for nested in filters {
                match scope(Some(nested), file) {
                    Scope::Nothing => return Scope::Nothing,
                    Scope::Unknown => all = Scope::Unknown,
                    Scope::Everything => {}
                }
            }
            all
        }
        Some(_) => Scope::Unknown,
    }
}

pub(super) fn open(store_dir: &Path) -> Option<InvertedFile> {
    let path = index_path(store_dir);
    if !path.exists() {
        return None;
    }
    match InvertedFile::open(&path) {
        Ok(file) => Some(file),
        Err(error) => {
            tracing::warn!("ignoring the sparse inverted index: {error}");
            None
        }
    }
}

pub(super) fn remove(store_dir: &Path) -> Result<()> {
    match std::fs::remove_file(index_path(store_dir)) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(version: u64) -> IndexMeta {
        IndexMeta {
            model: "m".into(),
            source_id: "s".into(),
            table_version: version,
            table_timestamp_nanos: 5,
        }
    }

    #[test]
    fn an_index_describes_only_the_exact_version_and_model_it_was_built_from() {
        assert!(describes(&meta(3), "m", 3, 5));
        assert!(!describes(&meta(3), "m", 4, 5), "another version");
        assert!(!describes(&meta(3), "x", 3, 5), "another model");
        assert!(
            !describes(&meta(3), "m", 3, 6),
            "a restored table can reuse a version number"
        );
        assert!(matches_table(&meta(3), 3, 5));
    }

    #[test]
    fn only_filters_that_select_every_indexed_row_or_none_are_answered() {
        let file = meta(1);
        let source = |s: &str| Filter::Eq("source_id".into(), s.into());
        let path = Filter::Eq("path".into(), "a.txt".into());

        assert_eq!(scope(None, &file), Scope::Everything);
        assert_eq!(scope(Some(&source("s")), &file), Scope::Everything);
        assert_eq!(scope(Some(&source("other")), &file), Scope::Nothing);
        assert_eq!(scope(Some(&Filter::And(vec![])), &file), Scope::Everything);
        assert_eq!(
            scope(Some(&Filter::And(vec![source("s")])), &file),
            Scope::Everything
        );
        assert_eq!(scope(Some(&path), &file), Scope::Unknown);
        assert_eq!(
            scope(Some(&Filter::And(vec![source("s"), path.clone()])), &file),
            Scope::Unknown
        );
        assert_eq!(
            scope(Some(&Filter::And(vec![source("other"), path])), &file),
            Scope::Nothing,
            "a conjunct that selects nothing decides the whole filter"
        );
        assert_eq!(
            scope(Some(&Filter::Neq("source_id".into(), "s".into())), &file),
            Scope::Unknown
        );
    }

    #[test]
    fn candidates_are_read_back_by_id_only_while_that_beats_a_scan() {
        assert_eq!(max_candidates(100_000), 25_000);
        assert_eq!(max_candidates(3), 0);
    }

    #[test]
    fn a_missing_or_garbage_file_is_no_index() {
        let dir = tempfile::tempdir().unwrap();
        assert!(open(dir.path()).is_none());

        std::fs::write(index_path(dir.path()), b"not an index at all").unwrap();
        assert!(open(dir.path()).is_none());

        remove(dir.path()).unwrap();
        remove(dir.path()).unwrap();
        assert!(!index_path(dir.path()).exists());
    }
}
