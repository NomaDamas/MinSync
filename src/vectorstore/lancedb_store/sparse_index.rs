use crate::error::{MinSyncError, Result};
use crate::sparse::inverted::{compact_segments, write_segment, InvertedFile};
use crate::sparse::{SparseVector, TopK};
use crate::vectorstore::Filter;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

pub(super) const DIR_NAME: &str = "sparse-index";
pub(super) const MANIFEST_FILE: &str = "manifest.json";
pub(super) const LEGACY_FILE_NAME: &str = "sparse-index.inv";
pub(super) const MANIFEST_VERSION: u32 = 1;
pub(super) const DEFAULT_MIN_ROWS: usize = 2_000;
pub(super) const DEFAULT_MAX_SEGMENTS: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SegmentEntry {
    pub id: u64,
    pub file: String,
    pub rows: usize,
    pub postings: u64,
    pub dead_slots: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SparseManifest {
    pub version: u32,
    pub model: String,
    pub single_source_id: Option<String>,
    pub next_segment_id: u64,
    pub segments: Vec<SegmentEntry>,
    pub table_version: u64,
    pub table_timestamp_nanos: u128,
    pub complete: bool,
}

impl SparseManifest {
    pub(super) fn matches_table(&self, version: u64, timestamp_nanos: u128) -> bool {
        self.table_version == version && self.table_timestamp_nanos == timestamp_nanos
    }

    pub(super) fn live_rows(&self) -> usize {
        self.segments
            .iter()
            .map(|seg| seg.rows.saturating_sub(seg.dead_slots.len()))
            .sum()
    }

    pub(super) fn total_rows(&self) -> usize {
        self.segments.iter().map(|seg| seg.rows).sum()
    }

    pub(super) fn total_dead(&self) -> usize {
        self.segments.iter().map(|seg| seg.dead_slots.len()).sum()
    }

    pub(super) fn should_compact(&self, force: bool) -> bool {
        if self.segments.is_empty() {
            return false;
        }
        if force {
            return self.segments.len() > 1 || self.total_dead() > 0;
        }
        self.segments.len() >= DEFAULT_MAX_SEGMENTS
            || (self.total_dead() >= 64 && self.total_dead() * 3 >= self.total_rows())
    }
}

pub(super) struct LoadedSparseIndex {
    pub manifest: SparseManifest,
    pub segments: Vec<InvertedFile>,
}

#[derive(Debug, Clone)]
enum RankedSource {
    Segment { seg_idx: usize, slot: u32 },
    Overlay(String),
}

impl RankedSource {
    fn tie_key(&self) -> (u8, usize, u32) {
        match self {
            Self::Segment { seg_idx, slot } => (0, *seg_idx, *slot),
            Self::Overlay(_) => (1, 0, 0),
        }
    }
}

pub(super) struct LazyRankedSparse {
    entries: Vec<(f32, RankedSource)>,
    cursor: usize,
}

impl LazyRankedSparse {
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn remaining(&self) -> usize {
        self.entries.len().saturating_sub(self.cursor)
    }

    pub(super) fn resolve_next_chunk(
        &mut self,
        loaded: &LoadedSparseIndex,
        overlay_upserted: Option<&HashMap<String, SparseVector>>,
        overlay_deleted: Option<&HashSet<String>>,
        limit: usize,
    ) -> Result<Vec<(f32, String)>> {
        if limit == 0 || self.cursor >= self.entries.len() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(limit.min(self.remaining()));
        while self.cursor < self.entries.len() && out.len() < limit {
            let (score, source) = &self.entries[self.cursor];
            let score = *score;
            let resolved = match source {
                RankedSource::Segment { seg_idx, slot } => {
                    let id = loaded.segments[*seg_idx].id(*slot)?;
                    if overlay_deleted.is_some_and(|deleted| deleted.contains(&id))
                        || overlay_upserted.is_some_and(|upserted| upserted.contains_key(&id))
                    {
                        self.cursor += 1;
                        continue;
                    }
                    id
                }
                RankedSource::Overlay(id) => id.clone(),
            };
            self.cursor += 1;
            out.push((score, resolved));
        }
        Ok(out)
    }
}

impl LoadedSparseIndex {
    pub(super) fn score_ranked_lazy(
        &self,
        query: &SparseVector,
        overlay_upserted: Option<&HashMap<String, SparseVector>>,
    ) -> Result<LazyRankedSparse> {
        if query.is_empty() {
            return Ok(LazyRankedSparse {
                entries: Vec::new(),
                cursor: 0,
            });
        }
        let mut entries: Vec<(f32, RankedSource)> = Vec::new();
        for (seg_idx, (seg, entry)) in self
            .segments
            .iter()
            .zip(&self.manifest.segments)
            .enumerate()
        {
            for (score, slot) in seg.score_slots_exact(query, &entry.dead_slots)? {
                entries.push((score, RankedSource::Segment { seg_idx, slot }));
            }
        }
        if let Some(upserted) = overlay_upserted {
            for (id, vector) in upserted {
                let score = query.dot(vector);
                if score.is_finite() && score > 0.0 {
                    entries.push((score, RankedSource::Overlay(id.clone())));
                }
            }
        }
        entries.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0).then_with(|| match (&a.1, &b.1) {
                (RankedSource::Overlay(la), RankedSource::Overlay(lb)) => la.cmp(lb),
                _ => a.1.tie_key().cmp(&b.1.tie_key()),
            })
        });
        Ok(LazyRankedSparse { entries, cursor: 0 })
    }

    pub(super) fn score_topk(
        &self,
        query: &SparseVector,
        overlay_upserted: Option<&HashMap<String, SparseVector>>,
        overlay_deleted: Option<&HashSet<String>>,
        k: usize,
    ) -> Result<Vec<(f32, String)>> {
        if k == 0 || query.is_empty() {
            return Ok(Vec::new());
        }
        let has_overlay = overlay_upserted.is_some_and(|m| !m.is_empty())
            || overlay_deleted.is_some_and(|s| !s.is_empty());
        let mut top = TopK::new(k);
        if !has_overlay {
            for (seg, entry) in self.segments.iter().zip(&self.manifest.segments) {
                for (score, id) in seg.score_exact(query, &entry.dead_slots, k)? {
                    top.offer(score, &id);
                }
            }
            return Ok(top.into_sorted());
        }

        for (seg, entry) in self.segments.iter().zip(&self.manifest.segments) {
            let mut accepted = 0usize;
            for (score, slot) in seg.score_slots_exact(query, &entry.dead_slots)? {
                let id = seg.id(slot)?;
                if overlay_deleted.is_some_and(|deleted| deleted.contains(&id))
                    || overlay_upserted.is_some_and(|upserted| upserted.contains_key(&id))
                {
                    continue;
                }
                top.offer(score, &id);
                accepted += 1;
                if accepted >= k {
                    break;
                }
            }
        }
        if let Some(upserted) = overlay_upserted {
            for (id, vector) in upserted {
                top.offer(query.dot(vector), id);
            }
        }
        Ok(top.into_sorted())
    }

    #[cfg(test)]
    pub(super) fn score_all_sorted(
        &self,
        query: &SparseVector,
        overlay_upserted: Option<&HashMap<String, SparseVector>>,
        overlay_deleted: Option<&HashSet<String>>,
    ) -> Result<Vec<(f32, String)>> {
        if query.is_empty() {
            return Ok(Vec::new());
        }
        let mut hits: Vec<(f32, String)> = Vec::new();
        for (seg, entry) in self.segments.iter().zip(&self.manifest.segments) {
            for (score, slot) in seg.score_slots_exact(query, &entry.dead_slots)? {
                let id = seg.id(slot)?;
                if overlay_deleted.is_some_and(|deleted| deleted.contains(&id))
                    || overlay_upserted.is_some_and(|upserted| upserted.contains_key(&id))
                {
                    continue;
                }
                hits.push((score, id));
            }
        }
        if let Some(upserted) = overlay_upserted {
            for (id, vector) in upserted {
                let score = query.dot(vector);
                if score.is_finite() && score > 0.0 {
                    hits.push((score, id.clone()));
                }
            }
        }
        hits.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        Ok(hits)
    }
}

pub(super) fn index_dir(store_dir: &Path) -> PathBuf {
    store_dir.join(DIR_NAME)
}

pub(super) fn manifest_path(store_dir: &Path) -> PathBuf {
    index_dir(store_dir).join(MANIFEST_FILE)
}

pub(super) fn legacy_index_path(store_dir: &Path) -> PathBuf {
    store_dir.join(LEGACY_FILE_NAME)
}

pub(super) fn segment_file_name(id: u64) -> String {
    format!("seg-{id:08}.inv")
}

pub(super) fn cleanup_interrupted_builds(store_dir: &Path) -> Result<()> {
    for entry in std::fs::read_dir(store_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if (name.starts_with(".minsync-sparse-index-") || name == LEGACY_FILE_NAME)
            && entry.file_type()?.is_file()
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
    let dir = index_dir(store_dir);
    if dir.is_dir() {
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            let name = entry.file_name();
            if name.to_string_lossy().starts_with(".minsync-sparse-")
                && entry.file_type()?.is_file()
            {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
    Ok(())
}

pub(super) fn cleanup_orphans(store_dir: &Path, active: Option<&SparseManifest>) -> Result<()> {
    let dir = index_dir(store_dir);
    if !dir.is_dir() {
        return Ok(());
    }
    let keep: HashSet<&str> = match active {
        Some(manifest) => manifest
            .segments
            .iter()
            .map(|seg| seg.file.as_str())
            .chain(std::iter::once(MANIFEST_FILE))
            .collect(),
        None => HashSet::new(),
    };
    for entry in std::fs::read_dir(&dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !keep.contains(name.as_ref()) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
    Ok(())
}

pub(super) fn read_manifest(store_dir: &Path) -> Option<SparseManifest> {
    let bytes = crate::incremental::fsio::read_with_retry(&manifest_path(store_dir)).ok()?;
    let manifest: SparseManifest = serde_json::from_slice(&bytes).ok()?;
    if manifest.version != MANIFEST_VERSION {
        return None;
    }
    Some(manifest)
}

pub(super) fn commit_manifest(store_dir: &Path, manifest: &SparseManifest) -> Result<()> {
    let dir = index_dir(store_dir);
    std::fs::create_dir_all(&dir)?;
    let bytes = serde_json::to_vec(manifest).map_err(|error| {
        MinSyncError::VectorStore(format!("sparse manifest serialize error: {error}"))
    })?;
    let mut temp = tempfile::Builder::new()
        .prefix(".minsync-sparse-manifest-")
        .tempfile_in(&dir)?;
    temp.write_all(&bytes)?;
    temp.as_file().sync_all()?;
    crate::incremental::fsio::persist_with_retry(temp, &manifest_path(store_dir))?;
    crate::incremental::fsio::sync_dir(&dir);
    Ok(())
}

pub(super) fn open(store_dir: &Path) -> Option<LoadedSparseIndex> {
    let manifest = read_manifest(store_dir)?;
    let dir = index_dir(store_dir);
    let mut segments = Vec::with_capacity(manifest.segments.len());
    for entry in &manifest.segments {
        let path = dir.join(&entry.file);
        match InvertedFile::open(&path) {
            Ok(file) => {
                if file.len() != entry.rows
                    || file.meta().model != manifest.model
                    || entry
                        .dead_slots
                        .iter()
                        .any(|&slot| slot as usize >= entry.rows)
                {
                    tracing::warn!(
                        "ignoring sparse inverted index: segment {} metadata mismatch",
                        entry.file
                    );
                    return None;
                }
                segments.push(file);
            }
            Err(error) => {
                tracing::warn!("ignoring the sparse inverted index: {error}");
                return None;
            }
        }
    }
    Some(LoadedSparseIndex { manifest, segments })
}

pub(super) fn remove(store_dir: &Path) -> Result<()> {
    match std::fs::remove_file(legacy_index_path(store_dir)) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    match std::fs::remove_dir_all(index_dir(store_dir)) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Scope {
    Everything,
    Nothing,
    Unknown,
}

pub(super) fn scope(filter: Option<&Filter>, single_source_id: Option<&str>) -> Scope {
    match filter {
        None => Scope::Everything,
        Some(Filter::Eq(field, value)) if field == "source_id" => match single_source_id {
            Some(expected) if value == expected => Scope::Everything,
            Some(_) => Scope::Nothing,
            None => Scope::Unknown,
        },
        Some(Filter::And(filters)) => {
            let mut all = Scope::Everything;
            for nested in filters {
                match scope(Some(nested), single_source_id) {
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

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_delta(
    store_dir: &Path,
    mut loaded: LoadedSparseIndex,
    upserted: &HashMap<String, SparseVector>,
    deleted: &HashSet<String>,
    inserted_sources: &HashSet<String>,
    table_version: u64,
    table_timestamp_nanos: u128,
    complete: bool,
    memory_postings: usize,
    min_rows: usize,
    force_compact: bool,
) -> Result<bool> {
    let dir = index_dir(store_dir);
    std::fs::create_dir_all(&dir)?;

    let invalidated: HashSet<&str> = deleted
        .iter()
        .map(String::as_str)
        .chain(upserted.keys().map(String::as_str))
        .collect();
    if !invalidated.is_empty() {
        for (seg, entry) in loaded.segments.iter().zip(&mut loaded.manifest.segments) {
            let newly_dead = seg.find_slots(&invalidated)?;
            if !newly_dead.is_empty() {
                entry.dead_slots.extend(newly_dead);
                entry.dead_slots.sort_unstable();
                entry.dead_slots.dedup();
            }
        }
    }

    let mut kept_entries = Vec::with_capacity(loaded.manifest.segments.len() + 1);
    let mut kept_files = Vec::with_capacity(loaded.segments.len() + 1);
    for (entry, file) in loaded.manifest.segments.into_iter().zip(loaded.segments) {
        if entry.dead_slots.len() < entry.rows {
            kept_entries.push(entry);
            kept_files.push(file);
        }
    }
    loaded.manifest.segments = kept_entries;
    loaded.segments = kept_files;

    if let Some(expected) = loaded.manifest.single_source_id.as_deref() {
        if inserted_sources.iter().any(|src| src != expected) {
            loaded.manifest.single_source_id = None;
        }
    }

    let source_label = loaded
        .manifest
        .single_source_id
        .as_deref()
        .unwrap_or_default();

    if !upserted.is_empty() {
        let seg_id = loaded.manifest.next_segment_id;
        loaded.manifest.next_segment_id += 1;
        let file = segment_file_name(seg_id);
        let seg_path = dir.join(&file);
        if let Some(stats) = write_segment(
            &seg_path,
            &loaded.manifest.model,
            source_label,
            table_version,
            table_timestamp_nanos,
            upserted.iter().map(|(id, vec)| (id.as_str(), vec)),
            memory_postings,
        )? {
            let opened = InvertedFile::open(&seg_path)?;
            loaded.manifest.segments.push(SegmentEntry {
                id: seg_id,
                file,
                rows: stats.rows,
                postings: stats.postings,
                dead_slots: Vec::new(),
            });
            loaded.segments.push(opened);
        }
    }

    if loaded.manifest.live_rows() < min_rows {
        remove(store_dir)?;
        return Ok(false);
    }

    if loaded.manifest.should_compact(force_compact) {
        let seg_id = loaded.manifest.next_segment_id;
        loaded.manifest.next_segment_id += 1;
        let file = segment_file_name(seg_id);
        let out_path = dir.join(&file);
        let inputs: Vec<(&InvertedFile, &[u32])> = loaded
            .segments
            .iter()
            .zip(&loaded.manifest.segments)
            .map(|(file, entry)| (file, entry.dead_slots.as_slice()))
            .collect();
        let source_label = loaded
            .manifest
            .single_source_id
            .as_deref()
            .unwrap_or_default();
        match compact_segments(
            &out_path,
            &loaded.manifest.model,
            source_label,
            table_version,
            table_timestamp_nanos,
            &inputs,
        )? {
            Some(stats) => {
                loaded.manifest.segments = vec![SegmentEntry {
                    id: seg_id,
                    file,
                    rows: stats.rows,
                    postings: stats.postings,
                    dead_slots: Vec::new(),
                }];
            }
            None => {
                remove(store_dir)?;
                return Ok(false);
            }
        }
    }

    loaded.manifest.table_version = table_version;
    loaded.manifest.table_timestamp_nanos = table_timestamp_nanos;
    loaded.manifest.complete = complete;
    commit_manifest(store_dir, &loaded.manifest)?;
    drop(loaded.segments);
    cleanup_orphans(store_dir, Some(&loaded.manifest))?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sv(pairs: &[(u32, f32)]) -> SparseVector {
        SparseVector::from_pairs(pairs.iter().copied())
    }

    #[test]
    fn scope_resolves_single_source_and_unknown_filters() {
        let source = |s: &str| Filter::Eq("source_id".into(), s.into());
        let path = Filter::Eq("path".into(), "a.txt".into());

        assert_eq!(scope(None, Some("s")), Scope::Everything);
        assert_eq!(scope(Some(&source("s")), Some("s")), Scope::Everything);
        assert_eq!(scope(Some(&source("other")), Some("s")), Scope::Nothing);
        assert_eq!(scope(Some(&source("s")), None), Scope::Unknown);
        assert_eq!(
            scope(Some(&Filter::And(vec![])), Some("s")),
            Scope::Everything
        );
        assert_eq!(
            scope(Some(&Filter::And(vec![source("s")])), Some("s")),
            Scope::Everything
        );
        assert_eq!(scope(Some(&path), Some("s")), Scope::Unknown);
        assert_eq!(
            scope(
                Some(&Filter::And(vec![source("s"), path.clone()])),
                Some("s")
            ),
            Scope::Unknown
        );
        assert_eq!(
            scope(Some(&Filter::And(vec![source("other"), path])), Some("s")),
            Scope::Nothing
        );
        assert_eq!(
            scope(
                Some(&Filter::Neq("source_id".into(), "s".into())),
                Some("s")
            ),
            Scope::Unknown
        );
    }

    #[test]
    fn multi_segment_append_overwrite_delete_and_compaction_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let initial = SparseManifest {
            version: MANIFEST_VERSION,
            model: "m".into(),
            single_source_id: Some("s".into()),
            next_segment_id: 1,
            segments: Vec::new(),
            table_version: 1,
            table_timestamp_nanos: 10,
            complete: true,
        };
        let loaded = LoadedSparseIndex {
            manifest: initial,
            segments: Vec::new(),
        };

        let mut batch1 = HashMap::new();
        batch1.insert("d1".into(), sv(&[(1, 2.0), (2, 1.0)]));
        batch1.insert("d2".into(), sv(&[(1, 5.0)]));
        let sources: HashSet<String> = ["s".into()].into_iter().collect();
        assert!(apply_delta(
            dir.path(),
            loaded,
            &batch1,
            &HashSet::new(),
            &sources,
            2,
            20,
            true,
            1000,
            1,
            false,
        )
        .unwrap());

        let loaded = open(dir.path()).unwrap();
        assert_eq!(loaded.manifest.segments.len(), 1);
        assert_eq!(
            loaded.score_topk(&sv(&[(1, 1.0)]), None, None, 5).unwrap(),
            vec![(5.0, "d2".into()), (2.0, "d1".into())]
        );

        let mut batch2 = HashMap::new();
        batch2.insert("d2".into(), sv(&[(1, 1.0), (3, 4.0)]));
        batch2.insert("d3".into(), sv(&[(1, 3.0)]));
        let mut deleted = HashSet::new();
        deleted.insert("d1".into());
        assert!(apply_delta(
            dir.path(),
            loaded,
            &batch2,
            &deleted,
            &sources,
            3,
            30,
            true,
            1000,
            1,
            false,
        )
        .unwrap());

        let loaded = open(dir.path()).unwrap();
        assert_eq!(loaded.manifest.segments.len(), 1);
        assert_eq!(loaded.manifest.live_rows(), 2);
        assert_eq!(
            loaded.score_topk(&sv(&[(1, 1.0)]), None, None, 5).unwrap(),
            vec![(3.0, "d3".into()), (1.0, "d2".into())]
        );

        let mut batch3 = HashMap::new();
        batch3.insert("d4".into(), sv(&[(1, 4.0)]));
        assert!(apply_delta(
            dir.path(),
            loaded,
            &batch3,
            &HashSet::new(),
            &sources,
            4,
            40,
            true,
            1000,
            1,
            false,
        )
        .unwrap());
        let loaded = open(dir.path()).unwrap();
        assert_eq!(loaded.manifest.segments.len(), 2);

        assert!(apply_delta(
            dir.path(),
            loaded,
            &HashMap::new(),
            &HashSet::new(),
            &HashSet::new(),
            5,
            50,
            true,
            1000,
            1,
            true,
        )
        .unwrap());
        let compacted = open(dir.path()).unwrap();
        assert_eq!(compacted.manifest.segments.len(), 1);
        assert_eq!(compacted.manifest.total_dead(), 0);
        let hits = compacted
            .score_topk(&sv(&[(1, 1.0)]), None, None, 5)
            .unwrap();
        let expected = [(4.0f32, "d4"), (3.0f32, "d3"), (1.0f32, "d2")];
        assert_eq!(hits.len(), expected.len());
        for ((score, id), (want_score, want_id)) in hits.iter().zip(expected) {
            assert_eq!(id, want_id);
            assert!((*score - want_score).abs() <= 0.02);
        }
    }

    #[test]
    fn missing_or_corrupt_manifest_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        assert!(open(dir.path()).is_none());

        std::fs::create_dir_all(index_dir(dir.path())).unwrap();
        std::fs::write(manifest_path(dir.path()), b"not json").unwrap();
        assert!(open(dir.path()).is_none());

        remove(dir.path()).unwrap();
        remove(dir.path()).unwrap();
        assert!(!index_dir(dir.path()).exists());
    }

    #[test]
    fn lazy_ranked_sparse_matches_eager_order_and_respects_overlays() {
        let dir = tempfile::tempdir().unwrap();
        let rows: HashMap<String, SparseVector> = (0..100usize)
            .map(|i| (format!("d{i:03}"), sv(&[(1, (i + 1) as f32 * 0.1)])))
            .collect();
        let sources: HashSet<String> = ["s".to_string()].into_iter().collect();
        let empty_loaded = LoadedSparseIndex {
            manifest: SparseManifest {
                version: MANIFEST_VERSION,
                model: "m".into(),
                single_source_id: Some("s".into()),
                next_segment_id: 1,
                segments: Vec::new(),
                table_version: 1,
                table_timestamp_nanos: 1,
                complete: true,
            },
            segments: Vec::new(),
        };
        assert!(apply_delta(
            dir.path(),
            empty_loaded,
            &rows,
            &HashSet::new(),
            &sources,
            1,
            1,
            true,
            1000,
            1,
            false,
        )
        .unwrap());
        let loaded = open(dir.path()).unwrap();
        let mut upserted = HashMap::new();
        upserted.insert("d099".to_string(), sv(&[(1, 0.05)]));
        upserted.insert("d_new".to_string(), sv(&[(1, 50.0)]));
        let mut deleted = HashSet::new();
        deleted.insert("d098".to_string());
        let query = sv(&[(1, 1.0)]);

        let eager = loaded
            .score_all_sorted(&query, Some(&upserted), Some(&deleted))
            .unwrap();
        let mut lazy = loaded.score_ranked_lazy(&query, Some(&upserted)).unwrap();
        let first_chunk = lazy
            .resolve_next_chunk(&loaded, Some(&upserted), Some(&deleted), 5)
            .unwrap();
        assert_eq!(first_chunk.len(), 5);
        assert_eq!(first_chunk[0].1, "d_new");
        let eager_ids: Vec<&str> = eager.iter().take(5).map(|(_, id)| id.as_str()).collect();
        let lazy_ids: Vec<&str> = first_chunk.iter().map(|(_, id)| id.as_str()).collect();
        assert_eq!(lazy_ids, eager_ids);
        assert!(lazy.remaining() > 80);
    }
}
