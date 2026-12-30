use crate::chunker::heading::HeadingContext;
use crate::chunker::{is_table_line, is_table_separator, min_table_row_budget, Chunker};
use crate::error::Result;
use crate::types::Chunk;
use chunk::{merge_splits, IncludeDelim, PatternSplitter};
use std::ops::Range;

pub struct RecursiveChunker {
    splitter: PatternSplitter,
    max_chunk_size: usize,
    schema_id: String,
    context: HeadingContext,
}

fn chars(text: &str) -> usize {
    text.chars().count()
}

impl RecursiveChunker {
    pub fn new(max_chunk_size: usize) -> Self {
        Self::with_context(max_chunk_size, HeadingContext::off(chars))
    }

    pub fn from_config(options: &crate::config::ChunkerOptions) -> Self {
        let context = HeadingContext::new(options.heading_context, options.max_chunk_size, chars);
        Self::with_context(context.body_cap(options.max_chunk_size), context)
    }

    fn with_context(max_chunk_size: usize, context: HeadingContext) -> Self {
        let patterns: &[&[u8]] = &[b"\n\n", b". ", b"? ", b"! ", b"\n"];

        Self {
            splitter: PatternSplitter::new(patterns),
            max_chunk_size,
            schema_id: context.schema_id("recursive"),
            context,
        }
    }
}

impl Chunker for RecursiveChunker {
    fn schema_id(&self) -> &str {
        &self.schema_id
    }

    fn chunk(&self, text: &str, path: &str) -> Result<Vec<Chunk>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let mut chunks: Vec<(usize, Chunk)> = Vec::new();
        let mut plain_start = 0;
        let mut lines = text.split_inclusive('\n').peekable();
        let mut offset = 0;

        while let Some(line) = lines.next() {
            let line_start = offset;
            offset += line.len();
            if !is_table_line(line) {
                continue;
            }

            let mut table = String::from(line);
            while let Some(next) = lines.next_if(|next| is_table_line(next)) {
                table.push_str(next);
                offset += next.len();
            }

            if line_start > plain_start {
                chunks.extend(self.chunk_plain(text, plain_start..line_start));
            }
            chunks.extend(
                self.chunk_table(&table)
                    .into_iter()
                    .map(|chunk| (line_start, chunk)),
            );
            plain_start = offset;
        }

        if plain_start < text.len() {
            chunks.extend(self.chunk_plain(text, plain_start..text.len()));
        }

        chunks.retain(|(_, chunk)| !chunk.text.trim().is_empty());
        Ok(self.context.apply(text, path, chunks))
    }
}

impl RecursiveChunker {
    fn chunk_plain(&self, source: &str, range: Range<usize>) -> Vec<(usize, Chunk)> {
        let text = &source[range.clone()];
        let bytes = text.as_bytes();
        let offsets = self.splitter.split(bytes, IncludeDelim::Prev, 0);
        let splits: Vec<&str> = offsets
            .into_iter()
            .filter_map(|(start, end)| std::str::from_utf8(&bytes[start..end]).ok())
            .collect();
        let merged = if splits.is_empty() {
            vec![text.to_string()]
        } else {
            let token_counts: Vec<usize> =
                splits.iter().map(|split| split.chars().count()).collect();
            merge_splits(&splits, &token_counts, self.max_chunk_size).merged
        };

        let mut cursor = range.start;
        let mut chunks = Vec::new();
        for piece in merged.iter().flat_map(|text| self.hard_cap(text)) {
            let rest = &source[cursor..range.end];
            let start = if rest.starts_with(piece.as_str()) {
                cursor
            } else {
                rest.find(piece.as_str())
                    .map_or(cursor, |found| cursor + found)
            };
            cursor = (start + piece.len()).min(range.end);
            chunks.push((start, chunk(piece)));
        }
        chunks
    }

    fn chunk_table(&self, table: &str) -> Vec<Chunk> {
        let lines: Vec<&str> = table.split_inclusive('\n').collect();
        let mut chunks = Vec::new();
        let mut index = 0;
        while index < lines.len() {
            if lines
                .get(index + 1)
                .is_some_and(|separator| is_table_separator(separator))
            {
                let mut end = index + 2;
                while end < lines.len() {
                    if lines
                        .get(end + 1)
                        .is_some_and(|separator| is_table_separator(separator))
                    {
                        break;
                    }
                    end += 1;
                }
                chunks.extend(self.chunk_single_table(&lines[index..end]));
                index = end;
            } else {
                chunks.extend(self.hard_cap(lines[index]).into_iter().map(chunk));
                index += 1;
            }
        }
        chunks
    }

    fn chunk_single_table(&self, lines: &[&str]) -> Vec<Chunk> {
        let header = format!("{}{}", lines[0], lines[1]);
        if lines.len() == 2 {
            return self.hard_cap(&header).into_iter().map(chunk).collect();
        }

        let header_chars = header.chars().count();
        let max_header = self
            .max_chunk_size
            .saturating_sub(min_table_row_budget(self.max_chunk_size));
        if header_chars > max_header {
            let mut chunks: Vec<Chunk> = self.hard_cap(&header).into_iter().map(chunk).collect();
            for row in &lines[2..] {
                chunks.extend(self.hard_cap(row).into_iter().map(chunk));
            }
            return chunks;
        }

        let row_limit = self.max_chunk_size - header_chars;
        let mut chunks = Vec::new();
        let mut current = String::new();
        let mut current_chars = 0usize;
        for row in &lines[2..] {
            let row_chars = row.chars().count();
            if row_chars <= row_limit {
                if !current.is_empty() && current_chars + row_chars > self.max_chunk_size {
                    tracing::debug!(
                        max_chunk_size = self.max_chunk_size,
                        "table chunk boundary falls inside a markdown table"
                    );
                    chunks.push(chunk(std::mem::take(&mut current)));
                    current_chars = 0;
                }
                if current.is_empty() {
                    current.push_str(&header);
                    current_chars = header_chars;
                }
                current.push_str(row);
                current_chars += row_chars;
            } else {
                if !current.is_empty() {
                    chunks.push(chunk(std::mem::take(&mut current)));
                    current_chars = 0;
                }
                for piece in split_chars(row, row_limit) {
                    if piece.trim().is_empty() {
                        continue;
                    }
                    let mut combined = String::with_capacity(header.len() + piece.len());
                    combined.push_str(&header);
                    combined.push_str(&piece);
                    chunks.push(chunk(combined));
                }
            }
        }
        if !current.is_empty() {
            chunks.push(chunk(current));
        }

        chunks
    }

    fn hard_cap(&self, text: &str) -> Vec<String> {
        let length = text.chars().count();
        if length <= self.max_chunk_size {
            return vec![text.to_string()];
        }

        tracing::warn!(
            original_length = length,
            max_chunk_size = self.max_chunk_size,
            "splitting overlong delimiter-less content at character boundaries"
        );
        split_chars(text, self.max_chunk_size)
    }
}

fn split_chars(text: &str, max_chars: usize) -> Vec<String> {
    let limit = max_chars.max(1);
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut count = 0usize;
    for character in text.chars() {
        current.push(character);
        count += 1;
        if count == limit {
            chunks.push(std::mem::take(&mut current));
            count = 0;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

fn chunk(text: String) -> Chunk {
    Chunk {
        text,
        chunk_type: "chunk".to_string(),
        heading_path: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_text() {
        let chunker = RecursiveChunker::new(100);

        let chunks = chunker.chunk("", "f.md").expect("chunk empty text");

        assert!(chunks.is_empty());
    }

    #[test]
    fn test_single_short_line() {
        let chunker = RecursiveChunker::new(100);

        let chunks = chunker
            .chunk("Hello world", "f.md")
            .expect("chunk single line");

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, "Hello world");
    }

    #[test]
    fn test_multi_paragraph() {
        let chunker = RecursiveChunker::new(18);
        let text = "First paragraph\n\nSecond paragraph\n\nThird paragraph";

        let chunks = chunker.chunk(text, "f.md").expect("chunk paragraphs");

        assert!(chunks.len() > 1);
        assert_eq!(chunks.concat_text(), text);
        assert!(chunks.iter().any(|chunk| chunk.text.ends_with("\n\n")));
    }

    #[test]
    fn test_merge_respects_max_chunk_size() {
        let max_chunk_size = 8;
        let chunker = RecursiveChunker::new(max_chunk_size);
        let text = "a. bb. ccc. dddd. unsplittablelongword";

        let chunks = chunker.chunk(text, "f.md").expect("chunk with max size");

        assert!(chunks.len() > 1);
        assert_eq!(chunks.concat_text(), text);
        for chunk in chunks {
            assert!(chunk.text.chars().count() <= max_chunk_size);
        }
    }

    #[test]
    fn test_table_keeps_header_and_data_row_together() {
        let chunker = RecursiveChunker::new(64);
        let text = "| h0500 | other |\n| --- | --- |\n| v0500 | value |";

        let chunks = chunker.chunk(text, "f.md").expect("chunk markdown table");

        assert!(chunks
            .iter()
            .any(|chunk| chunk.text.contains("h0500") && chunk.text.contains("v0500")));
    }

    #[test]
    fn test_table_parts_repeat_header_and_separator() {
        let chunker = RecursiveChunker::new(40);
        let text = "| header |\n| --- |\n| first |\n| second |\n| third |";

        let chunks = chunker.chunk(text, "f.md").expect("chunk markdown table");

        assert!(chunks.len() > 1);
        let header = "| header |";
        let separator = "| --- |";
        for chunk in chunks.iter().skip(1) {
            assert!(chunk.text.starts_with(&format!("{header}\n{separator}\n")));
        }
    }

    #[test]
    fn test_table_row_wider_than_max_chunk_size_is_hard_capped() {
        let max_chunk_size = 100;
        let chunker = RecursiveChunker::new(max_chunk_size);
        let blob = "x".repeat(2_000);
        let text = format!("| h | blob |\n| --- | --- |\n| 1 | {blob} |\n| 2 | short |\n");

        let chunks = chunker.chunk(&text, "f.md").expect("chunk wide table");

        assert!(
            chunks
                .iter()
                .all(|chunk| chunk.text.chars().count() <= max_chunk_size),
            "chunk lengths: {:?}",
            chunks
                .iter()
                .map(|chunk| chunk.text.chars().count())
                .collect::<Vec<_>>()
        );
        assert!(chunks.iter().any(|chunk| chunk.text.contains("short")));
        let xs: usize = chunks
            .iter()
            .map(|chunk| chunk.text.matches('x').count())
            .sum();
        assert_eq!(xs, 2_000, "no row content may be dropped");
    }

    #[test]
    fn test_table_header_alone_wider_than_max_chunk_size_is_hard_capped() {
        let max_chunk_size = 50;
        let chunker = RecursiveChunker::new(max_chunk_size);
        let columns: Vec<String> = (0..40).map(|index| format!("column{index}")).collect();
        let header = format!("| {} |\n", columns.join(" | "));
        let separator = format!("|{}|\n", " --- |".repeat(columns.len()));
        let text = format!("{header}{separator}| a |\n");

        let chunks = chunker.chunk(&text, "f.md").expect("chunk wide header");

        assert!(chunks
            .iter()
            .all(|chunk| chunk.text.chars().count() <= max_chunk_size));
    }

    #[test]
    fn test_delimiterless_line_is_hard_capped() {
        let max_chunk_size = 4096;
        let chunker = RecursiveChunker::new(max_chunk_size);
        let text = "x".repeat(8001);

        let chunks = chunker.chunk(&text, "f.md").expect("chunk long line");

        assert_eq!(chunks.concat_text(), text);
        assert!(chunks
            .iter()
            .all(|chunk| chunk.text.chars().count() <= max_chunk_size));
    }

    #[test]
    fn test_schema_id() {
        let chunker = RecursiveChunker::new(100);

        assert_eq!(chunker.schema_id(), "recursive");
    }

    #[test]
    fn test_whitespace_only_filtered() {
        let chunker = RecursiveChunker::new(10);
        let text = "  \n\nreal\n  ";

        let chunks = chunker.chunk(text, "f.md").expect("chunk whitespace");

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text.trim(), "real");
    }

    #[test]
    fn test_from_config() {
        let options = crate::config::ChunkerOptions {
            max_chunk_size: 8,
            delimiters: "\n".to_string(),
            ..Default::default()
        };
        let chunker = RecursiveChunker::from_config(&options);

        let chunks = chunker
            .chunk("alpha\nbeta\ngamma", "f.md")
            .expect("chunk from config");

        assert_eq!(chunker.schema_id(), "recursive");
        assert!(chunks.len() > 1);
        assert_eq!(chunks.concat_text(), "alpha\nbeta\ngamma");
    }

    #[test]
    fn test_korean_excel_table_chunks_carry_single_header_and_full_heading_path() {
        let header = "| Row | 구분 | 비목 | 세부항목 | 편성액 | 비고 |";
        let separator = "|---|---|---|---|---|---|";
        let mut doc =
            format!("## 세부예산\n\n### 2026년 세부 예산 편성 내역\n\n{header}\n{separator}\n");
        for row in 1..=250 {
            doc.push_str(&format!(
                "| {row} | 인건비 | 연구개발비 | 외부전문가활용비_{row} | {} | 내부검토 |\n",
                row * 10_000
            ));
        }

        let options = crate::config::ChunkerOptions {
            max_chunk_size: 512,
            heading_context: true,
            ..Default::default()
        };
        let chunker = RecursiveChunker::from_config(&options);
        let chunks = chunker
            .chunk(&doc, "예산내역.xlsx.md")
            .expect("chunk korean excel table");

        let table_chunks: Vec<&Chunk> = chunks
            .iter()
            .filter(|c| c.text.contains("| ") || c.text.contains(separator))
            .collect();
        assert!(table_chunks.len() > 5);

        let mut seen = vec![0usize; 251];
        for chunk in &table_chunks {
            assert!(chunk.heading_path.contains("세부예산"));
            assert!(chunk.heading_path.contains("2026년 세부 예산 편성 내역"));
            assert!(chunk.text.starts_with(&format!("{}\n", chunk.heading_path)));
            assert!(chunk.text.chars().count() <= 512);
            let lines: Vec<&str> = chunk.text.lines().collect();
            assert_eq!(lines.iter().filter(|&&l| l == header).count(), 1);
            assert_eq!(lines.iter().filter(|&&l| l == separator).count(), 1);
            let data_rows: Vec<&&str> = lines
                .iter()
                .filter(|&&l| l.starts_with("| ") && l != header)
                .collect();
            assert!(
                !data_rows.is_empty(),
                "orphan header chunk: {:?}",
                chunk.text
            );
            for line in data_rows {
                let marker = "외부전문가활용비_";
                let pos = line.find(marker).expect("marker");
                let id: usize = line[pos + marker.len()..]
                    .split_whitespace()
                    .next()
                    .expect("id")
                    .parse()
                    .expect("parse");
                seen[id] += 1;
            }
        }
        for (row, &count) in seen.iter().enumerate().skip(1) {
            assert_eq!(count, 1, "row {row} appeared {count} times");
        }
    }

    #[test]
    fn test_wide_korean_table_header_and_overlong_row_preserve_header_within_cap() {
        let cols: Vec<String> = (1..=15).map(|i| format!("예산항목컬럼{i:02}")).collect();
        let header = format!("| {} |", cols.join(" | "));
        let separator = format!("|{}|", vec!["---"; cols.len()].join("|"));
        let header_block = format!("{header}\n{separator}\n");
        let header_chars = header_block.chars().count();
        let max_chunk_size = (header_chars * 100) / 60;
        let long_payload = "가".repeat(max_chunk_size);
        let doc =
            format!("{header_block}| 1 | 정상행하나 |\n| 2 | {long_payload} |\n| 3 | 정상행둘 |\n");

        let chunks = RecursiveChunker::new(max_chunk_size)
            .chunk(&doc, "wide.md")
            .expect("chunk wide table");
        assert!(chunks.len() >= 4);

        let mut total_ga = 0usize;
        for chunk in &chunks {
            assert!(
                chunk.text.chars().count() <= max_chunk_size,
                "{} > {max_chunk_size}",
                chunk.text.chars().count()
            );
            let lines: Vec<&str> = chunk.text.lines().collect();
            assert_eq!(
                lines.iter().filter(|&&l| l == header).count(),
                1,
                "header missing: {:?}",
                chunk.text
            );
            assert_eq!(lines.iter().filter(|&&l| l == separator).count(), 1);
            assert!(lines.len() >= 3, "orphan header chunk: {:?}", chunk.text);
            total_ga += chunk.text.matches('가').count();
        }
        assert_eq!(total_ga, max_chunk_size);
        assert!(chunks.iter().any(|c| c.text.contains("정상행하나")));
        assert!(chunks.iter().any(|c| c.text.contains("정상행둘")));
    }

    #[test]
    fn test_is_table_separator_rejects_empty_and_colon_only_cells() {
        assert!(is_table_separator("|---|---|---|"));
        assert!(is_table_separator("| --- | --- |"));
        assert!(is_table_separator("|:---|---:|:---:|"));
        assert!(is_table_separator("|-|-|"));
        assert!(!is_table_separator("||"));
        assert!(!is_table_separator("| | |"));
        assert!(!is_table_separator("| : | : |"));
        assert!(!is_table_separator("| :: |"));
        assert!(!is_table_separator("| -:- |"));
        assert!(!is_table_separator("||---|"));
    }

    #[test]
    fn test_escaped_pipes_and_compact_gfm_table_chunking() {
        assert!(is_table_line("| A \\| B | C |"));
        assert!(!is_table_line("| A \\| B"));

        let header = "| 키 | 설명 | 값 |";
        let separator = "|:---|---:|:---:|";
        let mut doc = format!("{header}\n{separator}\n");
        for row in 1..=60 {
            doc.push_str(&format!("| k{row} | 좌 \\| 우 {row} | v{row} |\n"));
        }

        let chunks = RecursiveChunker::new(200)
            .chunk(&doc, "escaped.md")
            .expect("chunk escaped");
        assert!(chunks.len() > 3);
        let mut seen = vec![0usize; 61];
        for chunk in &chunks {
            assert!(chunk.text.chars().count() <= 200);
            let lines: Vec<&str> = chunk.text.lines().collect();
            assert_eq!(lines.iter().filter(|&&l| l == header).count(), 1);
            assert_eq!(lines.iter().filter(|&&l| l == separator).count(), 1);
            for line in lines.iter().filter(|&&l| l.starts_with("| k")) {
                let id: usize = line
                    .strip_prefix("| k")
                    .expect("prefix")
                    .split_whitespace()
                    .next()
                    .expect("id")
                    .parse()
                    .expect("parse");
                seen[id] += 1;
            }
        }
        for (row, &count) in seen.iter().enumerate().skip(1) {
            assert_eq!(count, 1, "row {row} count={count}");
        }
    }

    #[test]
    fn test_adjacent_tables_without_blank_line_stay_separate() {
        let doc = "| A | B |\n|---|---|\n| 1 | 2 |\n| C | D |\n|---|---|\n| 3 | 4 |\n";
        let chunks = RecursiveChunker::new(1000)
            .chunk(doc, "multi.md")
            .expect("chunk adjacent tables");

        assert_eq!(chunks.len(), 2, "chunks: {chunks:?}");
        assert!(chunks[0].text.contains("| A | B |") && !chunks[0].text.contains("| C | D |"));
        assert!(chunks[1].text.contains("| C | D |") && !chunks[1].text.contains("| A | B |"));
    }

    trait ChunkTextExt {
        fn concat_text(&self) -> String;
    }

    impl ChunkTextExt for [Chunk] {
        fn concat_text(&self) -> String {
            self.iter().map(|chunk| chunk.text.as_str()).collect()
        }
    }
}
