use super::SparseVector;
use crate::error::{MinSyncError, Result};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use tempfile::NamedTempFile;

const MAGIC: &[u8; 8] = b"MSINVIDX";
const FORMAT_V3: u32 = 3;
const FORMAT_V4: u32 = 4;
const FORMAT: u32 = FORMAT_V4;
const BLOCK_F32_FLAG: u8 = 0x80;
const MIN_QUANT_WEIGHT: f32 = 1e-12;
const MAX_QUANT_WEIGHT: f32 = 256.0;
const FOOTER_LEN: usize = 96;
const DIR_ENTRY: usize = 16;
const BLOCK: usize = 128;

fn corrupt(what: impl std::fmt::Display) -> MinSyncError {
    MinSyncError::VectorStore(format!("sparse inverted index: {what}"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexMeta {
    pub model: String,
    pub source_id: String,
    pub table_version: u64,
    pub table_timestamp_nanos: u128,
}

#[derive(Serialize, Deserialize)]
struct StoredMeta {
    model: String,
    source_id: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexStats {
    pub rows: usize,
    pub postings: u64,
    pub bytes: u64,
    pub passes: usize,
}

enum SourceTracker {
    Empty,
    Single(String),
    Multiple,
}

impl SourceTracker {
    fn observe(&mut self, source_id: &str) {
        match self {
            Self::Empty => *self = Self::Single(source_id.to_string()),
            Self::Single(existing) if existing == source_id => {}
            Self::Single(_) => *self = Self::Multiple,
            Self::Multiple => {}
        }
    }

    fn into_string(self) -> String {
        match self {
            Self::Single(s) => s,
            Self::Empty | Self::Multiple => String::new(),
        }
    }
}

fn pack(values: &[u32], width: u32, out: &mut Vec<u8>) {
    if width == 0 {
        return;
    }
    let (mut accumulator, mut bits) = (0u64, 0u32);
    for &value in values {
        debug_assert!(
            width == 32 || value >> width == 0,
            "value exceeds its width"
        );
        accumulator |= (value as u64) << bits;
        bits += width;
        while bits >= 8 {
            out.push(accumulator as u8);
            accumulator >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        out.push(accumulator as u8);
    }
}

fn unpack(bytes: &[u8], width: u32, out: &mut [u32]) {
    if width == 0 {
        out.fill(0);
        return;
    }
    let mask = (1u64 << width) - 1;
    let (mut accumulator, mut bits, mut at) = (0u64, 0u32, 0usize);
    for value in out.iter_mut() {
        while bits < width {
            accumulator |= (bytes[at] as u64) << bits;
            at += 1;
            bits += 8;
        }
        *value = (accumulator & mask) as u32;
        accumulator >>= width;
        bits -= width;
    }
}

fn use_quantized_weights(max_weight: f32) -> bool {
    max_weight.is_finite() && (MIN_QUANT_WEIGHT..=MAX_QUANT_WEIGHT).contains(&max_weight)
}

fn quantize_weight(weight: f32, max_weight: f32) -> u8 {
    ((weight / max_weight) * 255.0).round().clamp(1.0, 255.0) as u8
}

fn encode_posting_list(
    list: &mut [(u32, f32)],
    gaps: &mut [u32; BLOCK],
    written: u64,
    chunk: &mut Vec<u8>,
) -> Result<(u64, u32, f32)> {
    encode_posting_list_with_format(list, gaps, written, chunk, FORMAT)
}

fn encode_posting_list_with_format(
    list: &mut [(u32, f32)],
    gaps: &mut [u32; BLOCK],
    written: u64,
    chunk: &mut Vec<u8>,
    format: u32,
) -> Result<(u64, u32, f32)> {
    list.sort_unstable_by_key(|&(slot, _)| slot);
    if list.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(corrupt("a row lists one term twice"));
    }
    let offset = written + chunk.len() as u64;
    if list.is_empty() {
        return Ok((offset, 0, 0.0));
    }
    let max_weight = list.iter().map(|&(_, weight)| weight).fold(0.0, f32::max);
    let quantized = format == FORMAT_V4 && use_quantized_weights(max_weight);
    let mut next = 0u64;
    for block in list.chunks(BLOCK) {
        let mut widest = 0u32;
        for (gap, &(slot, _)) in gaps.iter_mut().zip(block) {
            *gap = (slot as u64 - next) as u32;
            next = slot as u64 + 1;
            widest |= *gap;
        }
        let width = 32 - widest.leading_zeros();
        let header = if format == FORMAT_V4 && !quantized {
            (width as u8) | BLOCK_F32_FLAG
        } else {
            width as u8
        };
        chunk.push(header);
        pack(&gaps[..block.len()], width, chunk);
        if quantized {
            for &(_, weight) in block {
                chunk.push(quantize_weight(weight, max_weight));
            }
        } else {
            for &(_, weight) in block {
                chunk.extend_from_slice(&weight.to_le_bytes());
            }
        }
    }
    Ok((offset, list.len() as u32, max_weight))
}

#[allow(clippy::too_many_arguments)]
fn finalize_index_file(
    out: BufWriter<NamedTempFile>,
    final_path: &Path,
    meta: StoredMeta,
    table_version: u64,
    table_timestamp_nanos: u128,
    postings_len: u64,
    postings_total: u64,
    directory: &[(u64, u32, f32)],
    sorted_ids: &[&str],
    passes: usize,
) -> Result<IndexStats> {
    finalize_index_file_with_format(
        out,
        final_path,
        meta,
        table_version,
        table_timestamp_nanos,
        postings_len,
        postings_total,
        directory,
        sorted_ids,
        passes,
        FORMAT,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_index_file_with_format(
    mut out: BufWriter<NamedTempFile>,
    final_path: &Path,
    meta: StoredMeta,
    table_version: u64,
    table_timestamp_nanos: u128,
    postings_len: u64,
    postings_total: u64,
    directory: &[(u64, u32, f32)],
    sorted_ids: &[&str],
    passes: usize,
    format: u32,
) -> Result<IndexStats> {
    let rows = sorted_ids.len();
    let meta_bytes = serde_json::to_vec(&meta).map_err(corrupt)?;
    out.write_all(&meta_bytes)?;
    for &(offset, count, max_weight) in directory {
        out.write_all(&offset.to_le_bytes())?;
        out.write_all(&count.to_le_bytes())?;
        out.write_all(&max_weight.to_le_bytes())?;
    }
    out.write_all(&postings_len.to_le_bytes())?;
    out.write_all(&0u32.to_le_bytes())?;
    out.write_all(&0f32.to_le_bytes())?;

    let mut blob_len = 0u64;
    out.write_all(&blob_len.to_le_bytes())?;
    for id in sorted_ids {
        blob_len += id.len() as u64;
        out.write_all(&blob_len.to_le_bytes())?;
    }
    for id in sorted_ids {
        out.write_all(id.as_bytes())?;
    }

    let terms = directory.len() as u64;
    let total = postings_len
        + meta_bytes.len() as u64
        + (terms + 1) * DIR_ENTRY as u64
        + (rows as u64 + 1) * 8
        + blob_len
        + FOOTER_LEN as u64;
    let mut footer = Vec::with_capacity(FOOTER_LEN);
    footer.extend_from_slice(MAGIC);
    footer.extend_from_slice(&format.to_le_bytes());
    footer.extend_from_slice(&0u32.to_le_bytes());
    footer.extend_from_slice(&table_version.to_le_bytes());
    footer.extend_from_slice(&table_timestamp_nanos.to_le_bytes());
    footer.extend_from_slice(&(rows as u64).to_le_bytes());
    footer.extend_from_slice(&terms.to_le_bytes());
    footer.extend_from_slice(&postings_total.to_le_bytes());
    footer.extend_from_slice(&postings_len.to_le_bytes());
    footer.extend_from_slice(&(meta_bytes.len() as u64).to_le_bytes());
    footer.extend_from_slice(&blob_len.to_le_bytes());
    footer.extend_from_slice(&total.to_le_bytes());
    debug_assert_eq!(footer.len(), FOOTER_LEN);
    out.write_all(&footer)?;

    let temp = out
        .into_inner()
        .map_err(|error| MinSyncError::Io(error.into_error()))?;
    if temp.as_file().metadata()?.len() != total {
        return Err(corrupt("the index was not written completely"));
    }
    temp.as_file().sync_all()?;
    crate::incremental::fsio::persist_with_retry(temp, final_path)?;
    if let Some(parent) = final_path.parent() {
        crate::incremental::fsio::sync_dir(parent);
    }
    Ok(IndexStats {
        rows,
        postings: postings_total,
        bytes: total,
        passes,
    })
}

pub struct IndexBuilder {
    final_path: PathBuf,
    model: String,
    table_version: u64,
    table_timestamp_nanos: u128,
    memory_postings: usize,
    format: u32,

    ids: Vec<String>,
    source_tracker: SourceTracker,
    counts: Vec<u32>,

    out: Option<BufWriter<NamedTempFile>>,
    rows: usize,
    slot_by_id: HashMap<String, u32>,
    seen: Vec<bool>,
    ranges: Vec<(u32, u32)>,
    postings_total: u64,
    written: u64,
    directory: Vec<(u64, u32, f32)>,
    pass: usize,

    flat: Vec<(u32, f32)>,
    start: Vec<usize>,
    fill: Vec<usize>,
    ordinal: usize,
}

impl IndexBuilder {
    pub fn new(
        path: &Path,
        model: &str,
        table_version: u64,
        table_timestamp_nanos: u128,
        memory_postings: usize,
    ) -> Result<Self> {
        Self::new_with_format(
            path,
            model,
            table_version,
            table_timestamp_nanos,
            memory_postings,
            FORMAT,
        )
    }

    fn new_with_format(
        path: &Path,
        model: &str,
        table_version: u64,
        table_timestamp_nanos: u128,
        memory_postings: usize,
        format: u32,
    ) -> Result<Self> {
        if path.parent().is_none() {
            return Err(corrupt("the index path has no directory"));
        }
        Ok(Self {
            final_path: path.to_path_buf(),
            model: model.to_string(),
            table_version,
            table_timestamp_nanos,
            memory_postings: memory_postings.max(1),
            format,
            ids: Vec::new(),
            source_tracker: SourceTracker::Empty,
            counts: Vec::new(),
            out: None,
            rows: 0,
            slot_by_id: HashMap::new(),
            seen: Vec::new(),
            ranges: Vec::new(),
            postings_total: 0,
            written: 0,
            directory: Vec::new(),
            pass: 0,
            flat: Vec::new(),
            start: Vec::new(),
            fill: Vec::new(),
            ordinal: 0,
        })
    }

    pub fn count_row(&mut self, id: &str, source_id: &str, indices: &[u32]) -> Result<()> {
        if indices.is_empty() {
            return Ok(());
        }
        if indices.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(corrupt("row terms are not strictly ascending"));
        }
        self.source_tracker.observe(source_id);
        if self.ids.len() >= u32::MAX as usize {
            return Err(corrupt("more than 2^32 rows"));
        }
        self.ids.push(id.to_string());
        if let Some(&last) = indices.last() {
            if last as usize >= self.counts.len() {
                self.counts.resize(last as usize + 1, 0);
            }
        }
        for &term in indices {
            self.counts[term as usize] += 1;
        }
        Ok(())
    }

    pub fn plan(&mut self) -> Result<usize> {
        let rows = self.ids.len();
        if rows == 0 {
            return Ok(0);
        }
        let mut order: Vec<u32> = (0..rows as u32).collect();
        order.sort_unstable_by(|&a, &b| self.ids[a as usize].cmp(&self.ids[b as usize]));
        if let Some(pair) = order
            .windows(2)
            .find(|pair| self.ids[pair[0] as usize] == self.ids[pair[1] as usize])
        {
            return Err(corrupt(format!(
                "row id {:?} appears twice",
                self.ids[pair[0] as usize]
            )));
        }
        self.rows = rows;
        self.slot_by_id.reserve(rows);
        for (slot, &ordinal) in order.iter().enumerate() {
            let id = std::mem::take(&mut self.ids[ordinal as usize]);
            self.slot_by_id.insert(id, slot as u32);
        }
        self.ids = Vec::new();
        self.seen = vec![false; rows];
        self.postings_total = self.counts.iter().map(|&c| c as u64).sum();

        let dir = self
            .final_path
            .parent()
            .ok_or_else(|| corrupt("the index path has no directory"))?;
        let temp = tempfile::Builder::new()
            .prefix(".minsync-sparse-index-")
            .tempfile_in(dir)?;
        self.out = Some(BufWriter::with_capacity(1 << 20, temp));
        self.directory = Vec::with_capacity(self.counts.len() + 1);

        let (mut low, mut total) = (0u32, 0usize);
        for (term, &count) in self.counts.iter().enumerate() {
            let count = count as usize;
            if total > 0 && total + count > self.memory_postings {
                self.ranges.push((low, term as u32));
                low = term as u32;
                total = 0;
            }
            total += count;
        }
        self.ranges.push((low, self.counts.len() as u32));
        self.begin_pass();
        Ok(self.ranges.len())
    }

    fn begin_pass(&mut self) {
        let (low, high) = self.ranges[self.pass];
        self.start.clear();
        let mut at = 0usize;
        for term in low..high {
            self.start.push(at);
            at += self.counts[term as usize] as usize;
        }
        self.start.push(at);
        self.fill = self.start[..self.start.len() - 1].to_vec();
        self.flat.clear();
        self.flat.resize(at, (0, 0.0));
        self.ordinal = 0;
        self.seen.iter_mut().for_each(|seen| *seen = false);
    }

    pub fn add_row(&mut self, id: &str, indices: &[u32], values: &[f32]) -> Result<()> {
        if indices.is_empty() {
            return Ok(());
        }
        if indices.len() != values.len() {
            return Err(corrupt("a row has a different number of terms and weights"));
        }
        if values
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
        {
            return Err(corrupt(
                "a row has a weight that is not finite and positive",
            ));
        }
        let slot = *self
            .slot_by_id
            .get(id)
            .ok_or_else(|| corrupt(format!("row {id:?} was not in the counting scan")))?;
        if self.seen[slot as usize] {
            return Err(corrupt(format!("row {id:?} appeared twice in one pass")));
        }
        self.seen[slot as usize] = true;
        self.ordinal += 1;
        let (low, high) = self.ranges[self.pass];
        let from = indices.partition_point(|&term| term < low);
        let to = indices.partition_point(|&term| term < high);
        for at in from..to {
            let term = (indices[at] - low) as usize;
            let cursor = self.fill[term];
            if cursor >= self.start[term + 1] {
                return Err(corrupt(
                    "a pass saw a term more often than the counting scan",
                ));
            }
            self.flat[cursor] = (slot, values[at]);
            self.fill[term] = cursor + 1;
        }
        Ok(())
    }

    pub fn end_pass(&mut self) -> Result<()> {
        if self.ordinal != self.rows {
            return Err(corrupt("a pass saw fewer rows than the counting scan"));
        }
        if self
            .fill
            .iter()
            .zip(&self.start[1..])
            .any(|(cursor, end)| cursor != end)
        {
            return Err(corrupt(
                "a pass saw a term less often than the counting scan",
            ));
        }
        let out = self
            .out
            .as_mut()
            .ok_or_else(|| corrupt("end_pass before plan"))?;
        let mut chunk: Vec<u8> = Vec::with_capacity(96 << 10);
        let mut gaps = [0u32; BLOCK];
        for window in self.start.windows(2) {
            let list = &mut self.flat[window[0]..window[1]];
            let entry = encode_posting_list_with_format(
                list,
                &mut gaps,
                self.written,
                &mut chunk,
                self.format,
            )?;
            self.directory.push(entry);
            if chunk.len() >= 64 << 10 {
                out.write_all(&chunk)?;
                self.written += chunk.len() as u64;
                chunk.clear();
            }
        }
        out.write_all(&chunk)?;
        self.written += chunk.len() as u64;
        self.pass += 1;
        if self.pass < self.ranges.len() {
            self.begin_pass();
        } else {
            self.flat = Vec::new();
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<Option<IndexStats>> {
        let Some(out) = self.out.take() else {
            return Ok(None);
        };
        if self.pass != self.ranges.len() || self.directory.len() != self.counts.len() {
            return Err(corrupt("the index was not written completely"));
        }
        let mut by_slot: Vec<&str> = vec![""; self.rows];
        for (id, &slot) in &self.slot_by_id {
            by_slot[slot as usize] = id;
        }
        finalize_index_file_with_format(
            out,
            &self.final_path,
            StoredMeta {
                model: self.model,
                source_id: self.source_tracker.into_string(),
            },
            self.table_version,
            self.table_timestamp_nanos,
            self.written,
            self.postings_total,
            &self.directory,
            &by_slot,
            self.ranges.len(),
            self.format,
        )
        .map(Some)
    }
}

pub fn write_segment<'a>(
    path: &Path,
    model: &str,
    source_id: &str,
    table_version: u64,
    table_timestamp_nanos: u128,
    rows: impl IntoIterator<Item = (&'a str, &'a SparseVector)>,
    memory_postings: usize,
) -> Result<Option<IndexStats>> {
    let entries: Vec<(&str, &SparseVector)> = rows
        .into_iter()
        .filter(|(_, vector)| !vector.is_empty())
        .collect();
    if entries.is_empty() {
        return Ok(None);
    }
    let mut builder = IndexBuilder::new(
        path,
        model,
        table_version,
        table_timestamp_nanos,
        memory_postings,
    )?;
    for &(id, vector) in &entries {
        builder.count_row(id, source_id, vector.indices())?;
    }
    for _ in 0..builder.plan()? {
        for &(id, vector) in &entries {
            builder.add_row(id, vector.indices(), vector.values())?;
        }
        builder.end_pass()?;
    }
    builder.finish()
}

pub fn compact_segments(
    out_path: &Path,
    model: &str,
    source_id: &str,
    table_version: u64,
    table_timestamp_nanos: u128,
    inputs: &[(&InvertedFile, &[u32])],
) -> Result<Option<IndexStats>> {
    let dir = out_path
        .parent()
        .ok_or_else(|| corrupt("the index path has no directory"))?;
    let mut live: Vec<(String, usize, u32)> = Vec::new();
    let mut max_terms = 0usize;
    for (seg_idx, &(segment, dead_slots)) in inputs.iter().enumerate() {
        max_terms = max_terms.max(segment.terms());
        let ids = segment.all_ids()?;
        let mut dead_cursor = 0usize;
        for (slot, id) in ids.into_iter().enumerate() {
            let slot_u32 = slot as u32;
            while dead_cursor < dead_slots.len() && dead_slots[dead_cursor] < slot_u32 {
                dead_cursor += 1;
            }
            if dead_cursor < dead_slots.len() && dead_slots[dead_cursor] == slot_u32 {
                continue;
            }
            live.push((id, seg_idx, slot_u32));
        }
    }
    if live.is_empty() {
        return Ok(None);
    }
    live.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    if let Some(pair) = live.windows(2).find(|pair| pair[0].0 == pair[1].0) {
        return Err(corrupt(format!(
            "compaction encountered duplicate live row id {:?}",
            pair[0].0
        )));
    }
    let mut remap: Vec<Vec<u32>> = inputs
        .iter()
        .map(|(segment, _)| vec![u32::MAX; segment.len()])
        .collect();
    for (new_slot, &(_, seg_idx, old_slot)) in live.iter().enumerate() {
        remap[seg_idx][old_slot as usize] = new_slot as u32;
    }

    let temp = tempfile::Builder::new()
        .prefix(".minsync-sparse-index-")
        .tempfile_in(dir)?;
    let mut out = BufWriter::with_capacity(1 << 20, temp);
    let mut chunk: Vec<u8> = Vec::with_capacity(96 << 10);
    let mut gaps = [0u32; BLOCK];
    let mut term_postings: Vec<(u32, f32)> = Vec::new();
    let mut directory: Vec<(u64, u32, f32)> = Vec::with_capacity(max_terms);
    let mut written = 0u64;
    let mut postings_total = 0u64;
    let mut last_non_empty_term = 0usize;

    for term in 0..max_terms as u32 {
        term_postings.clear();
        for (seg_idx, &(segment, _)) in inputs.iter().enumerate() {
            if term as usize >= segment.terms() {
                continue;
            }
            let seg_remap = &remap[seg_idx];
            segment.for_each_term_posting(term, |old_slot, weight| {
                let new_slot = seg_remap[old_slot as usize];
                if new_slot != u32::MAX {
                    term_postings.push((new_slot, weight));
                }
            })?;
        }
        let entry = encode_posting_list(&mut term_postings, &mut gaps, written, &mut chunk)?;
        if entry.1 > 0 {
            postings_total += entry.1 as u64;
            last_non_empty_term = term as usize + 1;
        }
        directory.push(entry);
        if chunk.len() >= 64 << 10 {
            out.write_all(&chunk)?;
            written += chunk.len() as u64;
            chunk.clear();
        }
    }
    out.write_all(&chunk)?;
    written += chunk.len() as u64;
    directory.truncate(last_non_empty_term);

    if postings_total == 0 {
        return Ok(None);
    }

    let sorted_ids: Vec<&str> = live.iter().map(|(id, _, _)| id.as_str()).collect();
    finalize_index_file(
        out,
        out_path,
        StoredMeta {
            model: model.to_string(),
            source_id: source_id.to_string(),
        },
        table_version,
        table_timestamp_nanos,
        written,
        postings_total,
        &directory,
        &sorted_ids,
        1,
    )
    .map(Some)
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    let mut done = 0;
    while done < buf.len() {
        let read =
            std::os::windows::fs::FileExt::seek_read(file, &mut buf[done..], offset + done as u64)?;
        if read == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        done += read;
    }
    Ok(())
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

fn f32_at(bytes: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

fn for_each_posting(
    bytes: &[u8],
    count: usize,
    rows: usize,
    format: u32,
    max_weight: f32,
    mut visit: impl FnMut(u32, f32),
) -> Result<()> {
    let (mut at, mut remaining, mut next) = (0usize, count, 0u64);
    let mut gaps = [0u32; BLOCK];
    let scale = max_weight / 255.0;
    while remaining > 0 {
        let n = remaining.min(BLOCK);
        let header = *bytes
            .get(at)
            .ok_or_else(|| corrupt("a posting list ends before its last block"))?;
        let (width, raw_f32) = if format == FORMAT_V3 {
            (header as u32, true)
        } else {
            (
                (header & !BLOCK_F32_FLAG) as u32,
                (header & BLOCK_F32_FLAG) != 0,
            )
        };
        if width > 32 {
            return Err(corrupt(format!("a block has a gap width of {width} bits")));
        }
        at += 1;
        let packed = (n * width as usize).div_ceil(8);
        let weights_at = at + packed;
        let weight_bytes = if raw_f32 { n * 4 } else { n };
        let end = weights_at + weight_bytes;
        if end > bytes.len() {
            return Err(corrupt("a posting list ends inside a block"));
        }
        unpack(&bytes[at..weights_at], width, &mut gaps[..n]);
        for (i, &gap) in gaps[..n].iter().enumerate() {
            let slot = next + gap as u64;
            if slot >= rows as u64 {
                return Err(corrupt(format!("a posting names row {slot} of {rows}")));
            }
            let weight = if raw_f32 {
                let w = f32_at(bytes, weights_at + i * 4);
                if !w.is_finite() || w < 0.0 {
                    return Err(corrupt("a posting weight is not finite and non-negative"));
                }
                w
            } else {
                let q = bytes[weights_at + i];
                if q == 0 {
                    return Err(corrupt("a quantized posting weight is zero"));
                }
                (q as f32) * scale
            };
            visit(slot as u32, weight);
            next = slot + 1;
        }
        at = end;
        remaining -= n;
    }
    if at != bytes.len() {
        return Err(corrupt("a posting list is longer than its postings"));
    }
    Ok(())
}

struct List {
    offset: u64,
    bytes: usize,
    count: usize,
    max_weight: f32,
}

pub struct InvertedFile {
    file: File,
    format: u32,
    meta: IndexMeta,
    rows: usize,
    terms: usize,
    postings_len: u64,
    directory_at: u64,
    id_offsets_at: u64,
    id_blob_at: u64,
    id_blob_len: u64,
}

impl InvertedFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = crate::incremental::fsio::open_with_retry(path)?;
        let length = file.metadata()?.len();
        if length < FOOTER_LEN as u64 {
            return Err(corrupt("file shorter than its trailer"));
        }
        let mut footer = [0u8; FOOTER_LEN];
        read_exact_at(&file, &mut footer, length - FOOTER_LEN as u64)?;
        if &footer[..8] != MAGIC {
            return Err(corrupt("not an index file"));
        }
        let format = u32_at(&footer, 8);
        if format != FORMAT_V3 && format != FORMAT_V4 {
            return Err(corrupt(format!("unsupported format {format}")));
        }
        let table_version = u64_at(&footer, 16);
        let table_timestamp_nanos =
            u128::from_le_bytes(footer[24..40].try_into().expect("16 bytes"));
        let rows = u64_at(&footer, 40);
        let terms = u64_at(&footer, 48);
        let postings_len = u64_at(&footer, 64);
        let meta_len = u64_at(&footer, 72);
        let blob_len = u64_at(&footer, 80);
        let total = u64_at(&footer, 88);
        let expected = [
            postings_len,
            meta_len,
            terms.saturating_add(1).saturating_mul(DIR_ENTRY as u64),
            rows.saturating_add(1).saturating_mul(8),
            blob_len,
            FOOTER_LEN as u64,
        ]
        .iter()
        .fold(0u64, |sum, &part| sum.saturating_add(part));
        if total != expected || length != total {
            return Err(corrupt(format!(
                "file is {length} bytes, trailer says {total} (expected {expected})"
            )));
        }
        let mut meta_bytes = vec![0u8; meta_len as usize];
        read_exact_at(&file, &mut meta_bytes, postings_len)?;
        let stored: StoredMeta = serde_json::from_slice(&meta_bytes).map_err(corrupt)?;
        let directory_at = postings_len + meta_len;
        let id_offsets_at = directory_at + (terms + 1) * DIR_ENTRY as u64;
        let id_blob_at = id_offsets_at + (rows + 1) * 8;
        Ok(Self {
            file,
            format,
            meta: IndexMeta {
                model: stored.model,
                source_id: stored.source_id,
                table_version,
                table_timestamp_nanos,
            },
            rows: rows as usize,
            terms: terms as usize,
            postings_len,
            directory_at,
            id_offsets_at,
            id_blob_at,
            id_blob_len: blob_len,
        })
    }

    pub fn meta(&self) -> &IndexMeta {
        &self.meta
    }

    pub fn len(&self) -> usize {
        self.rows
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    pub fn terms(&self) -> usize {
        self.terms
    }

    fn list(&self, term: u32) -> Result<Option<List>> {
        if term as usize >= self.terms {
            return Ok(None);
        }
        let mut raw = [0u8; 2 * DIR_ENTRY];
        read_exact_at(
            &self.file,
            &mut raw,
            self.directory_at + term as u64 * DIR_ENTRY as u64,
        )?;
        let offset = u64_at(&raw, 0);
        let count = u32_at(&raw, 8);
        let max_weight = f32_at(&raw, 12);
        let end = u64_at(&raw, DIR_ENTRY);
        if offset > end || end > self.postings_len {
            return Err(corrupt("the directory points outside the postings"));
        }
        if count == 0 {
            return if offset == end {
                Ok(None)
            } else {
                Err(corrupt("an empty list has bytes"))
            };
        }
        if !(max_weight.is_finite() && max_weight >= 0.0) {
            return Err(corrupt("a list has no valid weight bound"));
        }
        Ok(Some(List {
            offset,
            bytes: (end - offset) as usize,
            count: count as usize,
            max_weight,
        }))
    }

    pub fn posting_len(&self, term: u32) -> Result<usize> {
        Ok(self.list(term)?.map_or(0, |list| list.count))
    }

    pub fn for_each_term_posting(&self, term: u32, visit: impl FnMut(u32, f32)) -> Result<()> {
        let Some(list) = self.list(term)? else {
            return Ok(());
        };
        let mut buffer = vec![0u8; list.bytes];
        read_exact_at(&self.file, &mut buffer, list.offset)?;
        for_each_posting(
            &buffer,
            list.count,
            self.rows,
            self.format,
            list.max_weight,
            visit,
        )
    }

    pub fn id(&self, slot: u32) -> Result<String> {
        if slot as usize >= self.rows {
            return Err(corrupt(format!("row slot {slot} out of bounds")));
        }
        let mut raw = [0u8; 16];
        read_exact_at(&self.file, &mut raw, self.id_offsets_at + slot as u64 * 8)?;
        let (from, to) = (u64_at(&raw, 0), u64_at(&raw, 8));
        if to < from {
            return Err(corrupt("id offsets are not ascending"));
        }
        if to > self.id_blob_len {
            return Err(corrupt("id offsets point outside the id blob"));
        }
        let mut bytes = vec![0u8; (to - from) as usize];
        read_exact_at(&self.file, &mut bytes, self.id_blob_at + from)?;
        String::from_utf8(bytes).map_err(|_| corrupt("a row id is not UTF-8"))
    }

    pub fn all_ids(&self) -> Result<Vec<String>> {
        if self.rows == 0 {
            return Ok(Vec::new());
        }
        let mut raw_offsets = vec![0u8; (self.rows + 1) * 8];
        read_exact_at(&self.file, &mut raw_offsets, self.id_offsets_at)?;
        let mut blob = vec![0u8; self.id_blob_len as usize];
        read_exact_at(&self.file, &mut blob, self.id_blob_at)?;
        let mut ids = Vec::with_capacity(self.rows);
        for slot in 0..self.rows {
            let from = u64_at(&raw_offsets, slot * 8);
            let to = u64_at(&raw_offsets, (slot + 1) * 8);
            if to < from || to > self.id_blob_len {
                return Err(corrupt("id offsets are invalid"));
            }
            let s = std::str::from_utf8(&blob[from as usize..to as usize])
                .map_err(|_| corrupt("a row id is not UTF-8"))?;
            ids.push(s.to_string());
        }
        Ok(ids)
    }

    pub fn find_slot(&self, target: &str) -> Result<Option<u32>> {
        let mut low = 0usize;
        let mut high = self.rows;
        while low < high {
            let mid = low + (high - low) / 2;
            let current = self.id(mid as u32)?;
            match current.as_str().cmp(target) {
                Ordering::Equal => return Ok(Some(mid as u32)),
                Ordering::Less => low = mid + 1,
                Ordering::Greater => high = mid,
            }
        }
        Ok(None)
    }

    pub fn find_slots(&self, targets: &HashSet<&str>) -> Result<Vec<u32>> {
        if targets.is_empty() || self.rows == 0 {
            return Ok(Vec::new());
        }
        let mut matched = Vec::new();
        if targets.len().saturating_mul(16) >= self.rows {
            for (slot, id) in self.all_ids()?.into_iter().enumerate() {
                if targets.contains(id.as_str()) {
                    matched.push(slot as u32);
                }
            }
        } else {
            for &target in targets {
                if let Some(slot) = self.find_slot(target)? {
                    matched.push(slot);
                }
            }
            matched.sort_unstable();
        }
        Ok(matched)
    }

    pub fn score_slots_exact(
        &self,
        query: &SparseVector,
        dead_slots: &[u32],
    ) -> Result<Vec<(f32, u32)>> {
        if query.is_empty() || self.rows == 0 {
            return Ok(Vec::new());
        }
        let dead_mask = if dead_slots.is_empty() {
            None
        } else {
            let mut mask = vec![false; self.rows];
            for &slot in dead_slots {
                if (slot as usize) < self.rows {
                    mask[slot as usize] = true;
                }
            }
            Some(mask)
        };
        let mut scores = vec![0.0f32; self.rows];
        let mut seen = vec![false; self.rows];
        let mut touched: Vec<u32> = Vec::new();
        let mut buffer: Vec<u8> = Vec::new();
        for (&term, &q_weight) in query.indices().iter().zip(query.values()) {
            let Some(list) = self.list(term)? else {
                continue;
            };
            buffer.resize(list.bytes, 0);
            read_exact_at(&self.file, &mut buffer, list.offset)?;
            for_each_posting(
                &buffer,
                list.count,
                self.rows,
                self.format,
                list.max_weight,
                |slot, d_weight| {
                    let idx = slot as usize;
                    if dead_mask.as_ref().is_some_and(|mask| mask[idx]) {
                        return;
                    }
                    if !seen[idx] {
                        seen[idx] = true;
                        touched.push(slot);
                    }
                    scores[idx] += q_weight * d_weight;
                },
            )?;
        }
        let mut hits: Vec<(f32, u32)> = touched
            .into_iter()
            .filter_map(|slot| {
                let score = scores[slot as usize];
                (score.is_finite() && score > 0.0).then_some((score, slot))
            })
            .collect();
        hits.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        Ok(hits)
    }

    pub fn score_exact(
        &self,
        query: &SparseVector,
        dead_slots: &[u32],
        k: usize,
    ) -> Result<Vec<(f32, String)>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let mut hits = self.score_slots_exact(query, dead_slots)?;
        hits.truncate(k);
        let mut out = Vec::with_capacity(hits.len());
        for (score, slot) in hits {
            out.push((score, self.id(slot)?));
        }
        Ok(out)
    }

    pub fn candidates(&self, query: &SparseVector, k: usize) -> Result<Vec<String>> {
        Ok(self
            .score_exact(query, &[], k)?
            .into_iter()
            .map(|(_, id)| id)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::TopK;

    fn vector(pairs: &[(u32, f32)]) -> SparseVector {
        SparseVector::from_pairs(pairs.iter().copied())
    }

    type Rows = Vec<(String, SparseVector)>;

    fn full_scan(rows: &Rows, query: &SparseVector, k: usize) -> Vec<(f32, String)> {
        let mut top = TopK::new(k);
        for (id, row) in rows {
            top.offer(query.dot(row), id);
        }
        top.into_sorted()
    }

    fn quantization_error_bound(index: &InvertedFile, query: &SparseVector) -> f32 {
        let mut bound = 0.0f32;
        for (&term, &q_weight) in query.indices().iter().zip(query.values()) {
            if let Ok(Some(list)) = index.list(term) {
                if index.format == FORMAT_V4 && use_quantized_weights(list.max_weight) {
                    bound += q_weight * (list.max_weight / 255.0);
                }
            }
        }
        bound + 1e-4
    }

    fn assert_exact(index: &InvertedFile, rows: &Rows, query: &SparseVector, k: usize, ctx: &str) {
        let want = full_scan(rows, query, k);
        let got = index.score_exact(query, &[], k).unwrap();
        if index.format == FORMAT_V3 {
            assert_eq!(got, want, "{ctx}");
            return;
        }
        assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
        let bound = quantization_error_bound(index, query);
        let row_map: HashMap<&str, &SparseVector> =
            rows.iter().map(|(id, vec)| (id.as_str(), vec)).collect();
        for pair in got.windows(2) {
            let ordered =
                pair[0].0 > pair[1].0 || (pair[0].0 == pair[1].0 && pair[0].1 <= pair[1].1);
            assert!(ordered, "{ctx}: not sorted: {pair:?}");
        }
        for (got_score, got_id) in &got {
            let exact = query.dot(row_map[got_id.as_str()]);
            let err = (got_score - exact).abs();
            assert!(
                err <= bound + exact * 1e-4,
                "{ctx}: id={got_id} got={got_score} exact={exact} err={err} bound={bound}"
            );
        }
        if let (Some((got_last, _)), Some((want_last, _))) = (got.last(), want.last()) {
            let threshold = want_last - 2.0 * bound - want_last * 1e-4;
            assert!(
                *got_last >= threshold,
                "{ctx}: kth score dropped too far got={got_last} want={want_last} bound={bound}"
            );
            let got_ids: HashSet<&str> = got.iter().map(|(_, id)| id.as_str()).collect();
            let strict_cutoff = want_last + 2.0 * bound + want_last * 1e-4;
            for (want_score, want_id) in &want {
                if *want_score > strict_cutoff {
                    assert!(
                        got_ids.contains(want_id.as_str()),
                        "{ctx}: missed high-scoring doc {want_id} ({want_score} > {strict_cutoff})"
                    );
                }
            }
        }
    }

    fn write_with_format(
        path: &Path,
        rows: &Rows,
        memory_postings: usize,
        format: u32,
    ) -> Result<Option<IndexStats>> {
        let mut builder = IndexBuilder::new_with_format(path, "m", 7, 99, memory_postings, format)?;
        for (id, row) in rows {
            builder.count_row(id, "src", row.indices())?;
        }
        for pass in 0..builder.plan()? {
            let mut order: Vec<usize> = (0..rows.len()).collect();
            order.rotate_left(pass % rows.len().max(1));
            order.reverse();
            for at in order {
                let (id, row) = &rows[at];
                builder.add_row(id, row.indices(), row.values())?;
            }
            builder.end_pass()?;
        }
        builder.finish()
    }

    fn write(path: &Path, rows: &Rows, memory_postings: usize) -> Result<Option<IndexStats>> {
        write_with_format(path, rows, memory_postings, FORMAT)
    }

    fn build(dir: &Path, rows: &Rows, memory_postings: usize) -> InvertedFile {
        let path = dir.join("test.inv");
        write(&path, rows, memory_postings).expect("write index");
        InvertedFile::open(&path).expect("open index")
    }

    fn rows(items: &[(&str, &[(u32, f32)])]) -> Rows {
        items
            .iter()
            .map(|(id, pairs)| (id.to_string(), vector(pairs)))
            .collect()
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
    }

    fn random_vector(rng: &mut Lcg, vocab: u64, max_terms: u64) -> SparseVector {
        let terms = rng.next() % (max_terms + 1);
        vector(
            &(0..terms)
                .map(|_| {
                    let weight = (rng.next() % 1000 + 1) as f32 / 100.0;
                    ((rng.next() % vocab) as u32, weight)
                })
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn a_query_finds_exact_inner_products_for_rows_sharing_a_term() {
        let dir = tempfile::tempdir().unwrap();
        let data = rows(&[
            ("a", &[(1, 2.0), (5, 1.0)]),
            ("b", &[(5, 4.0)]),
            ("c", &[(9, 3.0)]),
        ]);
        let index = build(dir.path(), &data, 1000);
        let query = vector(&[(1, 1.0), (5, 0.5)]);

        let hits = index.score_exact(&query, &[], 10).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].1, "a");
        assert!((hits[0].0 - 2.5).abs() <= 0.02);
        assert_eq!(hits[1].1, "b");
        assert!((hits[1].0 - 2.0).abs() <= 0.02);
        assert_eq!(index.len(), 3);
        assert_eq!(index.meta().model, "m");
        assert_eq!(index.meta().source_id, "src");
        assert_eq!(index.meta().table_version, 7);
        assert_eq!(index.meta().table_timestamp_nanos, 99);
        assert_eq!(index.posting_len(5).unwrap(), 2);
        assert_eq!(index.find_slot("a").unwrap(), Some(0));
        assert_eq!(index.find_slot("b").unwrap(), Some(1));
        assert_eq!(index.find_slot("c").unwrap(), Some(2));
        assert_eq!(index.find_slot("z").unwrap(), None);
    }

    #[test]
    fn an_empty_query_or_k_zero_finds_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let index = build(dir.path(), &rows(&[("a", &[(1, 1.0)])]), 1000);

        assert!(index
            .score_exact(&SparseVector::default(), &[], 5)
            .unwrap()
            .is_empty());
        assert!(index
            .score_exact(&vector(&[(1, 1.0)]), &[], 0)
            .unwrap()
            .is_empty());
        assert!(index
            .score_exact(&vector(&[(77, 1.0)]), &[], 5)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn equal_scores_go_to_the_smaller_id_like_the_full_scan() {
        let dir = tempfile::tempdir().unwrap();
        let data = rows(&[
            ("d", &[(7, 1.0)]),
            ("b", &[(7, 1.0)]),
            ("c", &[(7, 1.0)]),
            ("a", &[(7, 1.0)]),
        ]);
        let index = build(dir.path(), &data, 1000);

        let hits = index.score_exact(&vector(&[(7, 1.0)]), &[], 3).unwrap();
        let ids: Vec<&str> = hits.iter().map(|(_, id)| id.as_str()).collect();
        assert_eq!(ids, ["a", "b", "c"]);
    }

    #[test]
    fn rows_tied_with_the_kth_score_match_full_scan() {
        let dir = tempfile::tempdir().unwrap();
        let mut data: Rows = (0..60)
            .map(|i| (format!("tie-{i:02}"), vector(&[(1, 2.0), (2, 1.0)])))
            .collect();
        data.extend((0..40).map(|i| (format!("low-{i:02}"), vector(&[(1, 0.5), (3, 1.0)]))));
        let index = build(dir.path(), &data, 1_000_000);
        let query = vector(&[(1, 1.0), (2, 1.0)]);

        for k in [1usize, 10, 59, 60, 61, 100] {
            assert_exact(&index, &data, &query, k, &format!("k {k}"));
        }
    }

    #[test]
    fn rows_without_terms_are_not_indexed_and_never_hits() {
        let dir = tempfile::tempdir().unwrap();
        let data = rows(&[("empty", &[]), ("a", &[(1, 1.0)])]);
        let index = build(dir.path(), &data, 1000);

        assert_eq!(index.len(), 1);
        assert_eq!(
            index
                .score_exact(&vector(&[(1, 1.0)]), &[], 5)
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn no_row_with_a_term_writes_no_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("none.inv");

        let stats = write(&path, &rows(&[("empty", &[])]), 1000).unwrap();

        assert!(stats.is_none());
        assert!(!path.exists());
    }

    #[test]
    fn a_row_whose_first_product_underflows_is_one_hit() {
        let dir = tempfile::tempdir().unwrap();
        let data = rows(&[("a", &[(1, 1e-30), (2, 1.0)]), ("b", &[(2, 0.5)])]);
        let index = build(dir.path(), &data, 1000);
        let query = vector(&[(1, 1e-30), (2, 1.0)]);

        let hits = index.score_exact(&query, &[], 10).unwrap();

        assert_exact(&index, &data, &query, 10, "underflow");
        assert_eq!(hits.iter().filter(|(_, id)| id == "a").count(), 1);
    }

    #[test]
    fn exact_scoring_matches_full_scan_for_random_corpora_and_memory_budgets() {
        let mut rng = Lcg(0x2545_F491_4F6C_DD1D);
        let dir = tempfile::tempdir().unwrap();
        for round in 0..24 {
            let vocab = [8u64, 40, 500][round % 3];
            let data: Rows = (0..(20 + rng.next() % 200))
                .map(|i| (format!("row-{i:04}"), random_vector(&mut rng, vocab, 12)))
                .collect();
            for budget in [1usize, 7, 1_000_000] {
                let index = build(dir.path(), &data, budget);
                for _ in 0..12 {
                    let query = random_vector(&mut rng, vocab, 6);
                    for k in [1usize, 3, 10, 1000] {
                        assert_exact(
                            &index,
                            &data,
                            &query,
                            k,
                            &format!("round {round} budget {budget} k {k} query {query:?}"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn dead_slots_are_excluded_from_scoring_and_removed_by_compaction() {
        let dir = tempfile::tempdir().unwrap();
        let seg1_data = rows(&[
            ("a", &[(1, 2.0), (2, 1.0)]),
            ("b", &[(1, 5.0)]),
            ("c", &[(2, 4.0)]),
        ]);
        let seg2_data = rows(&[("b", &[(1, 1.0), (3, 2.0)]), ("d", &[(1, 3.0), (2, 2.0)])]);
        let seg1_path = dir.path().join("seg-1.inv");
        let seg2_path = dir.path().join("seg-2.inv");
        write(&seg1_path, &seg1_data, 1000).unwrap();
        write(&seg2_path, &seg2_data, 1000).unwrap();
        let seg1 = InvertedFile::open(&seg1_path).unwrap();
        let seg2 = InvertedFile::open(&seg2_path).unwrap();

        let dead_in_seg1 = vec![
            seg1.find_slot("b").unwrap().unwrap(),
            seg1.find_slot("c").unwrap().unwrap(),
        ];
        let compacted_path = dir.path().join("compact.inv");
        let stats = compact_segments(
            &compacted_path,
            "m",
            "src",
            10,
            200,
            &[(&seg1, &dead_in_seg1), (&seg2, &[])],
        )
        .unwrap()
        .unwrap();
        assert_eq!(stats.rows, 3);

        let compacted = InvertedFile::open(&compacted_path).unwrap();
        assert_eq!(compacted.all_ids().unwrap(), vec!["a", "b", "d"]);
        let expected_live = rows(&[
            ("a", &[(1, 2.0), (2, 1.0)]),
            ("b", &[(1, 1.0), (3, 2.0)]),
            ("d", &[(1, 3.0), (2, 2.0)]),
        ]);
        for query in [
            vector(&[(1, 1.0)]),
            vector(&[(2, 1.0)]),
            vector(&[(1, 1.0), (2, 1.0), (3, 1.0)]),
        ] {
            assert_exact(&compacted, &expected_live, &query, 10, "compacted");
        }
    }

    #[test]
    fn a_list_with_big_gaps_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let rare = [0usize, 1, 40_000, 69_999];
        let data: Rows = (0..70_000usize)
            .map(|i| {
                let common = (6u32, 1.0 + (i % 1000) as f32 / 1000.0);
                let row = if rare.contains(&i) {
                    vector(&[(5, 1.0 + i as f32 / 70_000.0), common])
                } else {
                    vector(&[common])
                };
                (format!("row-{i:06}"), row)
            })
            .collect();
        let index = build(dir.path(), &data, 1_000_000);
        let query = vector(&[(5, 1.0)]);

        assert_exact(&index, &data, &query, 10, "rare term");
        assert_exact(&index, &data, &query, 2, "rare term, k 2");
    }

    #[test]
    fn rows_whose_score_overflows_do_not_hide_the_real_answers() {
        let dir = tempfile::tempdir().unwrap();
        let mut data: Rows = vec![
            ("huge".to_string(), vector(&[(1, 3.0e38)])),
            ("also-huge".to_string(), vector(&[(1, 2.9e38)])),
        ];
        data.extend((0..50).map(|i| (format!("row-{i:02}"), vector(&[(1, 1.0 + i as f32)]))));
        let index = build(dir.path(), &data, 1_000_000);
        let query = vector(&[(1, 1.0e3)]);

        for k in [1usize, 2, 5, 60] {
            assert_exact(&index, &data, &query, k, &format!("overflow, k {k}"));
        }
    }

    #[test]
    fn a_small_memory_budget_costs_passes_not_correctness() {
        let dir = tempfile::tempdir().unwrap();
        let data = rows(&[
            ("a", &[(1, 1.0), (2, 1.0), (3, 1.0)]),
            ("b", &[(1, 1.0), (2, 1.0)]),
        ]);

        let one_pass = write(&dir.path().join("x.inv"), &data, 1_000)
            .unwrap()
            .unwrap();
        let many = write(&dir.path().join("y.inv"), &data, 2).unwrap().unwrap();

        assert_eq!(one_pass.passes, 1);
        assert!(many.passes > 1);
        assert_eq!(one_pass.bytes, many.bytes);
        assert_eq!(
            std::fs::read(dir.path().join("x.inv")).unwrap(),
            std::fs::read(dir.path().join("y.inv")).unwrap(),
            "the file does not depend on how many passes wrote it"
        );
    }

    #[test]
    fn repeated_id_is_refused_and_multiple_sources_clear_single_source() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.inv");
        let v = vector(&[(1, 1.0)]);

        let mut builder = IndexBuilder::new(&path, "m", 1, 1, 100).unwrap();
        builder.count_row("a", "one", v.indices()).unwrap();
        builder.count_row("b", "two", v.indices()).unwrap();
        assert_eq!(builder.plan().unwrap(), 1);
        builder.add_row("a", v.indices(), v.values()).unwrap();
        builder.add_row("b", v.indices(), v.values()).unwrap();
        builder.end_pass().unwrap();
        builder.finish().unwrap();
        let index = InvertedFile::open(&path).unwrap();
        assert_eq!(index.meta().source_id, "");

        let mut dup = IndexBuilder::new(&path, "m", 1, 1, 100).unwrap();
        dup.count_row("a", "one", v.indices()).unwrap();
        dup.count_row("a", "one", v.indices()).unwrap();
        assert!(dup.plan().is_err());
    }

    #[test]
    fn a_pass_that_disagrees_with_the_counting_scan_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let data = rows(&[("a", &[(1, 1.0)]), ("b", &[(1, 1.0)])]);
        let start = |name: &str| {
            let mut builder = IndexBuilder::new(&dir.path().join(name), "m", 1, 1, 100).unwrap();
            for (id, row) in &data {
                builder.count_row(id, "s", row.indices()).unwrap();
            }
            assert_eq!(builder.plan().unwrap(), 1);
            builder
        };

        let mut missing = start("missing.inv");
        missing
            .add_row("a", data[0].1.indices(), data[0].1.values())
            .unwrap();
        assert!(missing.end_pass().is_err(), "row b was never seen");

        let mut twice = start("twice.inv");
        twice
            .add_row("a", data[0].1.indices(), data[0].1.values())
            .unwrap();
        assert!(
            twice
                .add_row("a", data[0].1.indices(), data[0].1.values())
                .is_err(),
            "row a was seen twice"
        );

        let mut stranger = start("stranger.inv");
        assert!(
            stranger
                .add_row("zzz", data[0].1.indices(), data[0].1.values())
                .is_err(),
            "a row the counting scan never saw"
        );
        assert!(!dir.path().join("missing.inv").exists());
    }

    #[test]
    fn a_damaged_file_is_rejected_when_opened_or_when_searched() {
        let dir = tempfile::tempdir().unwrap();
        let data = rows(&[("a", &[(1, 1.0), (2, 1.0)]), ("b", &[(2, 3.0)])]);
        let path = dir.path().join("x.inv");
        write(&path, &data, 100).unwrap();
        let good = std::fs::read(&path).unwrap();
        let query = vector(&[(1, 1.0), (2, 1.0)]);

        std::fs::write(&path, &good[..good.len() - 1]).unwrap();
        assert!(InvertedFile::open(&path).is_err());
        std::fs::write(&path, &good[..FOOTER_LEN - 1]).unwrap();
        assert!(InvertedFile::open(&path).is_err());
        let mut bad = good.clone();
        let footer = bad.len() - FOOTER_LEN;
        bad[footer] ^= 0xFF;
        std::fs::write(&path, &bad).unwrap();
        assert!(InvertedFile::open(&path).is_err());
        let mut bad = good.clone();
        bad[0] = 0xFF;
        std::fs::write(&path, &bad).unwrap();
        let index = InvertedFile::open(&path).expect("the trailer is intact");
        assert!(index.score_exact(&query, &[], 5).is_err());
    }

    #[test]
    fn id_offsets_outside_the_blob_are_rejected_before_allocation() {
        let dir = tempfile::tempdir().unwrap();
        let data = rows(&[("a", &[(1, 1.0)]), ("b", &[(1, 2.0)])]);
        let path = dir.path().join("x.inv");
        write(&path, &data, 100).unwrap();
        let index = InvertedFile::open(&path).unwrap();
        let offset = index.id_offsets_at as usize + 8;
        let blob_len = index.id_blob_len;
        drop(index);
        let good = std::fs::read(&path).unwrap();
        for end in [blob_len + 1, u64::MAX] {
            let mut bad = good.clone();
            bad[offset..offset + 8].copy_from_slice(&end.to_le_bytes());
            std::fs::write(&path, &bad).unwrap();
            let index = InvertedFile::open(&path).unwrap();
            assert!(index.score_exact(&vector(&[(1, 1.0)]), &[], 2).is_err());
        }
    }

    #[test]
    fn bit_packing_round_trips_at_every_width() {
        let mut rng = Lcg(3);
        for width in 0..=32u32 {
            let mask = if width == 32 {
                u32::MAX
            } else {
                (1u32 << width) - 1
            };
            for len in [1usize, 2, 7, 127, 128] {
                let mut values: Vec<u32> = (0..len)
                    .map(|_| ((rng.next() << 8) ^ rng.next()) as u32 & mask)
                    .collect();
                values[0] = mask;
                if len > 1 {
                    values[1] = 0;
                }
                let mut packed = Vec::new();
                pack(&values, width, &mut packed);
                assert_eq!(packed.len(), (len * width as usize).div_ceil(8));

                let mut back = vec![0u32; len];
                unpack(&packed, width, &mut back);

                assert_eq!(back, values, "width {width} len {len}");
            }
        }
    }

    #[test]
    fn v3_format_is_readable_exact_and_compacts_to_v4() {
        let dir = tempfile::tempdir().unwrap();
        let data = rows(&[
            ("a", &[(1, 2.0), (5, 1.0)]),
            ("b", &[(5, 4.0), (9, 0.75)]),
            ("c", &[(1, 0.5), (9, 3.0)]),
        ]);
        let v3_path = dir.path().join("legacy-v3.inv");
        write_with_format(&v3_path, &data, 1000, FORMAT_V3).unwrap();
        let v3 = InvertedFile::open(&v3_path).unwrap();
        assert_eq!(v3.format, FORMAT_V3);
        let query = vector(&[(1, 1.0), (5, 0.5), (9, 0.25)]);
        assert_eq!(
            v3.score_exact(&query, &[], 10).unwrap(),
            full_scan(&data, &query, 10)
        );

        let compacted_path = dir.path().join("compacted-v4.inv");
        compact_segments(&compacted_path, "m", "src", 8, 100, &[(&v3, &[])])
            .unwrap()
            .unwrap();
        let v4 = InvertedFile::open(&compacted_path).unwrap();
        assert_eq!(v4.format, FORMAT_V4);
        assert_exact(&v4, &data, &query, 10, "v3 compacted to v4");
    }

    #[test]
    fn v4_quantized_index_cuts_size_and_preserves_ranking() {
        let mut rng = Lcg(0xA5A5_1234_9876_5432);
        let dir = tempfile::tempdir().unwrap();
        let data: Rows = (0..500usize)
            .map(|i| {
                let terms = 40 + (rng.next() % 40);
                let vec = vector(
                    &(0..terms)
                        .map(|_| {
                            let w = (rng.next() % 300 + 1) as f32 / 100.0;
                            ((rng.next() % 300) as u32, w)
                        })
                        .collect::<Vec<_>>(),
                );
                (format!("doc-{i:04}"), vec)
            })
            .collect();
        let v3_path = dir.path().join("splade-v3.inv");
        let v4_path = dir.path().join("splade-v4.inv");
        let v3_stats = write_with_format(&v3_path, &data, 1_000_000, FORMAT_V3)
            .unwrap()
            .unwrap();
        let v4_stats = write_with_format(&v4_path, &data, 1_000_000, FORMAT_V4)
            .unwrap()
            .unwrap();
        assert!(
            v4_stats.bytes * 22 < v3_stats.bytes * 10,
            "expected >2.2x size reduction: v3={} v4={}",
            v3_stats.bytes,
            v4_stats.bytes
        );

        let v3 = InvertedFile::open(&v3_path).unwrap();
        let v4 = InvertedFile::open(&v4_path).unwrap();
        for _ in 0..20 {
            let query = vector(
                &(0..8)
                    .map(|_| {
                        (
                            (rng.next() % 300) as u32,
                            (rng.next() % 200 + 1) as f32 / 100.0,
                        )
                    })
                    .collect::<Vec<_>>(),
            );
            let want = v3.score_exact(&query, &[], 10).unwrap();
            let got = v4.score_exact(&query, &[], 10).unwrap();
            let want_ids: HashSet<&str> = want.iter().map(|(_, id)| id.as_str()).collect();
            let overlap = got
                .iter()
                .filter(|(_, id)| want_ids.contains(id.as_str()))
                .count();
            assert!(
                overlap >= 9,
                "expected >=9/10 top-10 overlap, got {overlap}"
            );
            let bound = quantization_error_bound(&v4, &query);
            assert!(
                (got[0].0 - want[0].0).abs() <= bound,
                "top-1 score delta too large: got={:?} want={:?} bound={bound}",
                got[0],
                want[0]
            );
            assert_exact(&v4, &data, &query, 10, "v4 splade ranking");
        }
    }
}
