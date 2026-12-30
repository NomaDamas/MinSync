use crate::chunker::heading::{HeadingContext, Measure};
use crate::chunker::{is_table_line, is_table_separator, min_table_row_budget, Chunker};
use crate::config::{Config, DEFAULT_SPARSE_MAX_LENGTH};
use crate::embedder::context_limit::budget;
use crate::error::Result;
use crate::types::Chunk;

const LONG_RUN: usize = 16;

#[derive(Debug, Clone, Copy)]
struct Tokens {
    hangul: usize,
}

const LOCAL: Tokens = Tokens { hangul: 3 };
const REMOTE: Tokens = Tokens { hangul: 4 };

pub(crate) fn tokens_upper(text: &str) -> usize {
    LOCAL.count(text)
}

fn remote_tokens_upper(text: &str) -> usize {
    REMOTE.count(text)
}

impl Tokens {
    fn count(self, text: &str) -> usize {
        let mut halves = 0;
        let mut run = 0;
        let mut run_halves = 0;
        for ch in text.chars() {
            if ch.is_ascii() && !ch.is_ascii_whitespace() {
                run += 1;
                run_halves += ascii_halves(ch);
                continue;
            }
            halves += run_weight(run, run_halves) + self.char_halves(ch);
            run = 0;
            run_halves = 0;
        }
        (halves + run_weight(run, run_halves)).div_ceil(2)
    }

    fn char_halves(self, ch: char) -> usize {
        match ch {
            _ if ch.is_ascii() => 1,
            '\u{AC00}'..='\u{D7A3}' => self.hangul,
            _ => 2 * ch.len_utf8(),
        }
    }

    fn fitting_prefix(self, text: &str, limit: usize) -> usize {
        let limit = limit.saturating_mul(2);
        let mut halves = 0;
        let mut run = 0;
        let mut run_halves = 0;
        for (index, ch) in text.char_indices() {
            let open = if ch.is_ascii() && !ch.is_ascii_whitespace() {
                run += 1;
                run_halves += ascii_halves(ch);
                run_weight(run, run_halves)
            } else {
                halves += run_weight(run, run_halves) + self.char_halves(ch);
                run = 0;
                run_halves = 0;
                0
            };
            if halves + open > limit {
                return index;
            }
        }
        text.len()
    }
}

fn ascii_halves(ch: char) -> usize {
    if ch.is_ascii_alphabetic() {
        1
    } else {
        2
    }
}

fn run_weight(run: usize, run_halves: usize) -> usize {
    if run >= LONG_RUN {
        2 * run
    } else {
        run_halves
    }
}

pub struct LineCdcChunker {
    budget: usize,
    tokens: Tokens,
    schema_id: String,
    context: HeadingContext,
}

impl LineCdcChunker {
    pub fn new(budget: usize) -> Self {
        Self::with_context(budget, LOCAL, HeadingContext::off(tokens_upper))
    }

    pub fn from_config(config: &Config) -> Self {
        let id = config.embedder.id.as_str();
        let remote =
            !config.is_sparse_only() && (id.starts_with("openai:") || id.starts_with("tei:"));
        let (tokens, measure): (Tokens, Measure) = if remote {
            (REMOTE, remote_tokens_upper)
        } else {
            (LOCAL, tokens_upper)
        };
        let room = |max_length: usize, prefix: &Option<String>| {
            budget(max_length).saturating_sub(prefix.as_deref().map_or(0, measure))
        };
        let sparse = config
            .sparse
            .max_length
            .unwrap_or(DEFAULT_SPARSE_MAX_LENGTH);
        let mut cap = config
            .chunker
            .options
            .max_chunk_size
            .min(room(sparse, &config.sparse.passage_prefix));
        if let Some(max_length) = crate::embedder::dense_max_length(config) {
            cap = cap.min(room(max_length, &config.embedder.passage_prefix));
        }
        let context = HeadingContext::new(config.chunker.options.heading_context, cap, measure);
        Self::with_context(context.body_cap(cap), tokens, context)
    }

    fn with_context(budget: usize, tokens: Tokens, context: HeadingContext) -> Self {
        Self {
            budget: budget.max(1),
            tokens,
            schema_id: context.schema_id("line-cdc"),
            context,
        }
    }

    pub fn budget(&self) -> usize {
        self.budget
    }
}

impl Chunker for LineCdcChunker {
    fn schema_id(&self) -> &str {
        &self.schema_id
    }

    fn chunk(&self, text: &str, path: &str) -> Result<Vec<Chunk>> {
        let count = |text: &str| self.tokens.count(text);
        let mut builder = Builder::new(self.budget, self.tokens);
        let groups = groups(text);
        let mut table = Table::None;
        for (index, group) in groups.iter().enumerate() {
            let line = &text[group.start..group.line_end];
            let tail_blank = group.end > group.line_end;
            let next = groups
                .get(index + 1)
                .map(|next| &text[next.start..next.line_end]);

            let role = match table {
                _ if !is_table_line(line) => Role::Text,
                Table::Header(_, _) if is_table_separator(line) => Role::Separator,
                _ if !tail_blank && next.is_some_and(is_table_separator) => Role::Header,
                _ => Role::Row,
            };
            let body = &text[group.start..group.end];
            let tokens = count(body);

            match role {
                Role::Text => {
                    finish_table(&mut table, text, count, &mut builder);
                    builder.push_group(body, group.start, tokens, None);
                    builder.maybe_cut(line, tokens, weight(line, tail_blank, next));
                }
                Role::Header => {
                    if matches!(table, Table::None) {
                        builder.emit();
                    } else {
                        finish_table(&mut table, text, count, &mut builder);
                    }
                    table = Table::Header(group.start, group.end);
                }
                Role::Separator => {
                    if let Table::Header(start, _) = table {
                        let header = &text[start..group.end];
                        table = Table::Rows {
                            start,
                            header,
                            tokens: count(header),
                            emitted_row: false,
                        };
                        if tail_blank {
                            finish_table(&mut table, text, count, &mut builder);
                        }
                    }
                }
                Role::Row => match table {
                    Table::Rows {
                        start,
                        header,
                        tokens: header_tokens,
                        ref mut emitted_row,
                    } => {
                        if header_tokens <= builder.max_table_header_tokens() {
                            *emitted_row = true;
                            builder.push_group(
                                body,
                                group.start,
                                tokens,
                                Some((header, header_tokens)),
                            );
                            builder.maybe_cut_table(
                                line,
                                tokens,
                                weight(line, tail_blank, next),
                                header_tokens,
                            );
                        } else {
                            if !*emitted_row {
                                *emitted_row = true;
                                builder.push_group(header, start, header_tokens, None);
                            }
                            builder.push_group(body, group.start, tokens, None);
                            builder.maybe_cut(line, tokens, weight(line, tail_blank, next));
                        }
                        if tail_blank {
                            finish_table(&mut table, text, count, &mut builder);
                        }
                    }
                    Table::None => {
                        builder.push_group(body, group.start, tokens, None);
                        builder.maybe_cut(line, tokens, weight(line, tail_blank, next));
                    }
                    Table::Header(_, _) => {
                        finish_table(&mut table, text, count, &mut builder);
                        builder.push_group(body, group.start, tokens, None);
                        builder.maybe_cut(line, tokens, weight(line, tail_blank, next));
                    }
                },
            }
        }
        finish_table(&mut table, text, count, &mut builder);
        let chunks = builder
            .finish()
            .into_iter()
            .filter(|(_, text)| !text.trim().is_empty())
            .map(|(start, text)| {
                (
                    start,
                    Chunk {
                        text,
                        chunk_type: "chunk".to_string(),
                        heading_path: String::new(),
                    },
                )
            })
            .collect();
        Ok(self.context.apply(text, path, chunks))
    }
}

struct Group {
    start: usize,
    line_end: usize,
    end: usize,
}

fn groups(text: &str) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        let start = offset;
        offset += line.len();
        if line.trim().is_empty() {
            if let Some(last) = groups.last_mut() {
                last.end = offset;
                continue;
            }
        }
        groups.push(Group {
            start,
            line_end: offset,
            end: offset,
        });
    }
    groups
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Text,
    Header,
    Separator,
    Row,
}

#[derive(Clone, Copy)]
enum Table<'a> {
    None,
    Header(usize, usize),
    Rows {
        start: usize,
        header: &'a str,
        tokens: usize,
        emitted_row: bool,
    },
}

fn finish_table<'a>(
    table: &mut Table<'a>,
    source: &'a str,
    count: impl Fn(&str) -> usize,
    builder: &mut Builder,
) {
    match std::mem::replace(table, Table::None) {
        Table::None => {}
        Table::Header(start, end) => {
            let body = &source[start..end];
            builder.push_group(body, start, count(body), None);
            builder.emit();
        }
        Table::Rows {
            start,
            header,
            tokens,
            emitted_row,
        } => {
            if !emitted_row {
                builder.push_group(header, start, tokens, None);
            }
            builder.emit();
        }
    }
}

fn weight(line: &str, tail_blank: bool, next: Option<&str>) -> u64 {
    const STRONG: u64 = 16;
    const NEUTRAL: u64 = 4;
    const WEAK: u64 = 1;
    let trimmed = line.trim();
    let next_opens_block =
        next.is_some_and(|next| is_heading(next) || (is_table_line(next) && !is_table_line(line)));
    if is_heading(line) {
        WEAK
    } else if tail_blank || next_opens_block || ends_sentence(trimmed) {
        STRONG
    } else if wraps(trimmed, next) {
        WEAK
    } else {
        NEUTRAL
    }
}

fn is_heading(line: &str) -> bool {
    let content = line.trim_start_matches(' ');
    if line.len() - content.len() > 3 {
        return false;
    }
    let level = content.bytes().take_while(|&byte| byte == b'#').count();
    (1..=6).contains(&level)
        && content[level..]
            .chars()
            .next()
            .is_none_or(char::is_whitespace)
}

fn ends_sentence(trimmed: &str) -> bool {
    trimmed
        .trim_end_matches(['"', '\'', ')', ']', '”', '’', '」', '』', '*'])
        .chars()
        .next_back()
        .is_some_and(is_sentence_end)
}

fn is_sentence_end(ch: char) -> bool {
    matches!(
        ch,
        '.' | '!'
            | '?'
            | ':'
            | ';'
            | '。'
            | '！'
            | '？'
            | '…'
            | '다'
            | '요'
            | '죠'
            | '음'
            | '임'
            | '함'
            | '됨'
    )
}

fn wraps(trimmed: &str, next: Option<&str>) -> bool {
    !trimmed.contains('|')
        && trimmed
            .chars()
            .last()
            .is_some_and(|ch| ch.is_alphanumeric() || ch == ',' || ch == '-')
        && next
            .and_then(|next| next.trim_start().chars().next())
            .is_some_and(char::is_alphanumeric)
}

fn line_hash(line: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in line.trim_end().bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(0x94d0_49bb_1331_11eb);
    hash ^ (hash >> 31)
}

struct Builder {
    budget: usize,
    tokens: Tokens,
    min: usize,
    avg: usize,
    chunks: Vec<(usize, String)>,
    current: String,
    start: usize,
    size: usize,
}

impl Builder {
    fn new(budget: usize, tokens: Tokens) -> Self {
        Self {
            budget,
            tokens,
            min: budget / 4,
            avg: budget / 2,
            chunks: Vec::new(),
            current: String::new(),
            start: 0,
            size: 0,
        }
    }

    fn emit(&mut self) {
        if !self.current.is_empty() {
            self.chunks
                .push((self.start, std::mem::take(&mut self.current)));
        }
        self.size = 0;
    }

    fn make_room(&mut self, tokens: usize) {
        if self.size + tokens > self.budget {
            self.emit();
        }
    }

    fn max_table_header_tokens(&self) -> usize {
        self.budget
            .saturating_sub(min_table_row_budget(self.budget))
    }

    fn push_group(
        &mut self,
        text: &str,
        offset: usize,
        tokens: usize,
        header: Option<(&str, usize)>,
    ) {
        let header = header.filter(|&(_, tokens)| tokens <= self.max_table_header_tokens());
        let limit = self.budget - header.map_or(0, |(_, tokens)| tokens);
        let pieces = if tokens <= limit {
            vec![(text, tokens)]
        } else {
            split_long(text, limit, self.tokens)
                .into_iter()
                .map(|piece| (piece, self.tokens.count(piece)))
                .collect()
        };
        let split_table_row = header.is_some() && pieces.len() > 1;
        let mut piece_offset = offset;
        for (piece, tokens) in pieces {
            if split_table_row && piece.trim().is_empty() {
                piece_offset += piece.len();
                continue;
            }
            if split_table_row {
                self.emit();
            } else {
                self.make_room(tokens);
            }
            if self.current.is_empty() {
                self.start = piece_offset;
                if let Some((header, header_tokens)) = header {
                    self.current.push_str(header);
                    self.size = header_tokens;
                }
            }
            self.current.push_str(piece);
            self.size += tokens;
            piece_offset += piece.len();
        }
    }

    fn maybe_cut(&mut self, line: &str, tokens: usize, weight: u64) {
        self.maybe_cut_in(line, tokens, weight, self.size, self.min, self.avg);
    }

    fn maybe_cut_table(&mut self, line: &str, tokens: usize, weight: u64, header_tokens: usize) {
        let body_budget = self.budget.saturating_sub(header_tokens);
        let body_size = self.size.saturating_sub(header_tokens);
        self.maybe_cut_in(
            line,
            tokens,
            weight,
            body_size,
            body_budget / 4,
            body_budget / 2,
        );
    }

    fn maybe_cut_in(
        &mut self,
        line: &str,
        tokens: usize,
        weight: u64,
        size: usize,
        min: usize,
        avg: usize,
    ) {
        if size < min {
            return;
        }
        let target = if size < avg { avg } else { avg / 4 }.max(1);
        let draw = u128::from(line_hash(line) >> 11) * (4 * target as u128);
        if draw < (tokens as u128 * u128::from(weight)) << 53 {
            self.emit();
        }
    }

    fn finish(mut self) -> Vec<(usize, String)> {
        self.emit();
        self.chunks
    }
}

fn split_long(text: &str, limit: usize, tokens: Tokens) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut rest = text;
    loop {
        let fit = tokens.fitting_prefix(rest, limit);
        if fit == rest.len() {
            if !rest.is_empty() {
                pieces.push(rest);
            }
            return pieces;
        }
        let cut = preferred_cut(&rest[..fit]).unwrap_or(fit);
        let cut = if cut == 0 {
            rest.chars().next().map_or(rest.len(), char::len_utf8)
        } else {
            cut
        };
        pieces.push(&rest[..cut]);
        rest = &rest[cut..];
    }
}

fn preferred_cut(window: &str) -> Option<usize> {
    let floor = window.len() / 2;
    let mut whitespace = None;
    let mut previous: Option<char> = None;
    for (index, ch) in window.char_indices().rev() {
        if index < floor {
            break;
        }
        if ch.is_whitespace() {
            let end = index + ch.len_utf8();
            if previous.is_none_or(|after| !after.is_whitespace()) {
                whitespace.get_or_insert(end);
            }
            let before = window[..index].chars().next_back();
            if before.is_some_and(is_sentence_end) {
                return Some(end);
            }
        }
        previous = Some(ch);
    }
    whitespace
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use std::collections::HashMap;

    const BUDGET: usize = 1843;

    fn chunks(text: &str) -> Vec<String> {
        LineCdcChunker::new(BUDGET)
            .chunk(text, "doc.md")
            .expect("chunk")
            .into_iter()
            .map(|chunk| chunk.text)
            .collect()
    }

    fn changed(before: &[String], after: &[String]) -> usize {
        let mut old: HashMap<&str, usize> = HashMap::new();
        for chunk in before {
            *old.entry(chunk.as_str()).or_default() += 1;
        }
        after
            .iter()
            .filter(|chunk| match old.get_mut(chunk.as_str()) {
                Some(count) if *count > 0 => {
                    *count -= 1;
                    false
                }
                _ => true,
            })
            .count()
    }

    fn record_rows(rows: std::ops::Range<usize>) -> String {
        rows.map(|row| {
            format!(
                "[예산!A{row}:F{row}] 구분: 인건비 | 비목: 항목 {row} | 편성액: {} | 비고: 내부\n",
                row * 1_000
            )
        })
        .collect()
    }

    fn pipe_table(rows: usize) -> String {
        let mut table = String::from("| 번호 | 비목 | 금액 |\n| --- | --- | --- |\n");
        for row in 0..rows {
            table.push_str(&format!("| {row} | 항목 {row} | {} |\n", row * 7));
        }
        table
    }

    fn wrapped_prose(paragraphs: usize) -> String {
        let mut text = String::new();
        for paragraph in 0..paragraphs {
            let mut words = String::new();
            for sentence in 0..(3 + paragraph % 4) {
                words.push_str(&format!(
                    "Paragraph {paragraph} sentence {sentence} explains how the budget of \
                     department {} was allocated and reviewed by the committee. ",
                    paragraph * 31 + sentence
                ));
            }
            let mut line = String::new();
            for word in words.split_whitespace() {
                if line.len() + word.len() > 60 {
                    text.push_str(line.trim_end());
                    text.push('\n');
                    line.clear();
                }
                line.push_str(word);
                line.push(' ');
            }
            text.push_str(line.trim_end());
            text.push_str("\n\n");
        }
        text
    }

    fn ends_a_sentence(chunk: &str) -> bool {
        let trimmed = chunk.trim_end();
        trimmed.ends_with('.') || chunk.ends_with("\n\n")
    }

    #[test]
    fn no_chunk_exceeds_the_token_budget() {
        let blob: String = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo0NTY3ODkrLw".repeat(400);
        let korean = "예산 편성액은 742,000원이며 비고는 내부 검토 중입니다. ".repeat(600);
        let documents = [
            record_rows(0..5_000),
            pipe_table(3_000),
            wrapped_prose(300),
            format!("intro\n{blob}\noutro\n"),
            format!("{korean}\n짧은 줄\n"),
            "1234567890 ".repeat(5_000),
        ];
        for document in &documents {
            for chunk in chunks(document) {
                assert!(
                    tokens_upper(&chunk) <= BUDGET,
                    "{} > {BUDGET}: {:?}",
                    tokens_upper(&chunk),
                    &chunk[..chunk.len().min(120)]
                );
            }
        }
    }

    #[test]
    fn chunks_end_at_line_ends_and_reassemble_the_source() {
        for document in [record_rows(0..5_000), wrapped_prose(300)] {
            let chunks = chunks(&document);

            assert!(chunks.len() > 10, "{} chunks", chunks.len());
            assert!(chunks.iter().all(|chunk| chunk.ends_with('\n')));
            assert_eq!(chunks.concat(), document);
        }
    }

    #[test]
    fn only_a_line_over_the_budget_is_cut_inside() {
        let long = "가나다라 마바사 아자차. ".repeat(2_000);
        let document = format!("before\n{long}\nafter\n");

        let chunks = chunks(&document);

        assert_eq!(chunks.concat(), document);
        let inside = chunks.iter().filter(|chunk| !chunk.ends_with('\n')).count();
        assert!(inside >= 2, "the long line was not split: {inside}");
        for chunk in chunks.iter().filter(|chunk| !chunk.ends_with('\n')) {
            assert!(
                chunk.ends_with(". "),
                "cut mid-sentence: {:?}",
                &chunk[chunk.len() - 20..]
            );
        }
    }

    #[test]
    fn boundaries_resync_after_edits_to_a_30000_row_sheet() {
        let before = record_rows(0..30_000);
        let old = chunks(&before);

        let inserted = format!("{}{}", record_rows(100_000..100_001), before);
        let top = changed(&old, &chunks(&inserted));
        assert!(
            top * 100 <= old.len(),
            "insert at top changed {top} of {}",
            old.len()
        );

        let edited = before.replacen("비목: 항목 15000 ", "비목: 항목 15000 수정 ", 1);
        assert_ne!(edited, before);
        let middle = changed(&old, &chunks(&edited));
        assert!(middle <= 2, "editing one row changed {middle} chunks");

        let appended = format!("{before}{}", record_rows(100_000..100_001));
        let end = changed(&old, &chunks(&appended));
        assert!(end <= 1, "appending one row changed {end} chunks");
    }

    #[test]
    fn boundaries_resync_after_a_paragraph_is_added_to_prose() {
        let before = wrapped_prose(400);
        let old = chunks(&before);

        let after = format!("A new opening paragraph was added to the report.\n\n{before}");
        let top = changed(&old, &chunks(&after));

        assert!(
            top <= 3,
            "adding a paragraph changed {top} of {} chunks",
            old.len()
        );
    }

    #[test]
    fn prose_chunks_end_at_sentence_or_paragraph_ends() {
        let chunks = chunks(&wrapped_prose(400));
        let body = &chunks[..chunks.len() - 1];

        let sentence_ends = body.iter().filter(|chunk| ends_a_sentence(chunk)).count();

        assert!(
            sentence_ends * 100 >= body.len() * 85,
            "{sentence_ends} of {} chunks end a sentence",
            body.len()
        );
    }

    #[test]
    fn every_chunk_with_table_rows_starts_its_rows_with_the_header() {
        let document = format!(
            "# 예산\n\n머리말 문단입니다.\n\n{}\n맺음말입니다.\n",
            pipe_table(4_000)
        );

        let chunks = chunks(&document);

        let with_rows: Vec<&String> = chunks
            .iter()
            .filter(|chunk| chunk.contains("| 항목 "))
            .collect();
        assert!(with_rows.len() > 5, "{} chunks hold rows", with_rows.len());
        for chunk in with_rows {
            let header = chunk.find("| 번호 | 비목 | 금액 |\n| --- | --- | --- |\n");
            let first_row = chunk.find("| 항목 ").expect("row");
            assert!(
                header.is_some_and(|header| header < first_row),
                "rows without their header: {:?}",
                &chunk[..chunk.len().min(80)]
            );
        }
        assert!(chunks
            .iter()
            .all(|chunk| !chunk.ends_with("| --- | --- | --- |\n")));
    }

    #[test]
    fn cut_points_are_fixed_across_releases() {
        let document = format!("{}{}", record_rows(0..3_000), wrapped_prose(60));
        let lengths: Vec<usize> = chunks(&document).iter().map(String::len).collect();

        let digest = crate::id::content_hash(&format!("{lengths:?}"));

        assert_eq!(
            digest,
            "01768e30bcdb8d5d8bffb65d3cb3a73bf770add461d64594b44b47ab33662cb8"
        );
    }

    fn config(edit: impl FnOnce(&mut Config)) -> Config {
        let mut config = Config::default_for("12345678-1234-4234-9234-123456789abc");
        config.chunker.id = "line-cdc".to_string();
        config.chunker.options.heading_context = false;
        edit(&mut config);
        config
    }

    #[test]
    fn the_budget_is_what_both_encoders_take_whole() {
        assert_eq!(LineCdcChunker::from_config(&config(|_| {})).budget(), 1840);
        let small = config(|config| config.chunker.options.max_chunk_size = 500);
        assert_eq!(LineCdcChunker::from_config(&small).budget(), 500);
        let remote = config(|config| {
            config.embedder.id = "openai:text-embedding-3-small".to_string();
            config.sparse.max_length = Some(8192);
        });
        assert_eq!(LineCdcChunker::from_config(&remote).budget(), 4096);
        let sparse_only = config(|config| {
            config.embedder.id = "none".to_string();
            config.sparse.max_length = Some(1024);
        });
        assert_eq!(LineCdcChunker::from_config(&sparse_only).budget(), 921 - 3);
        let prefixed = config(|config| {
            config.embedder.id = "tei:intfloat/multilingual-e5-small".to_string();
            config.embedder.max_length = Some(512);
            config.embedder.passage_prefix = Some("passage: ".to_string());
        });
        assert_eq!(LineCdcChunker::from_config(&prefixed).budget(), 460 - 5);
        let heading = config(|config| config.chunker.options.heading_context = true);
        assert_eq!(
            LineCdcChunker::from_config(&heading).budget(),
            1840 - 1840 / 8
        );
    }

    #[test]
    fn line_cdc_is_selectable_by_id() {
        let chunker = crate::chunker::create_chunker(&config(|_| {})).expect("create");
        assert_eq!(chunker.schema_id(), "line-cdc");
    }

    #[test]
    fn the_token_bound_counts_digits_punctuation_long_runs_and_unusual_chars_in_full() {
        assert_eq!(tokens_upper("budget is ok"), 6);
        assert_eq!(tokens_upper("742,000"), 7);
        assert_eq!(tokens_upper("abcdefghijklmnop"), 16);
        assert_eq!(tokens_upper("abcdefghijklmno"), 8);
        assert_eq!(tokens_upper("예산"), 3);
        assert_eq!(tokens_upper("\u{034F}\u{2007}"), 5);
    }

    #[test]
    fn korean_excel_table_chunks_carry_single_header_and_full_heading_path() {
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

        let cfg = config(|c| {
            c.chunker.options.heading_context = true;
            c.chunker.options.max_chunk_size = 512;
        });
        let chunker = LineCdcChunker::from_config(&cfg);
        let chunks = chunker
            .chunk(&doc, "예산내역.xlsx.md")
            .expect("chunk korean excel table");

        let table_chunks: Vec<&Chunk> = chunks
            .iter()
            .filter(|c| c.text.contains("| ") || c.text.contains(separator))
            .collect();
        assert!(
            table_chunks.len() > 3,
            "got {} table chunks",
            table_chunks.len()
        );

        let mut seen = vec![0usize; 251];
        for chunk in &table_chunks {
            assert!(
                chunk.heading_path.contains("세부예산"),
                "missing sheet heading in {:?}",
                chunk.heading_path
            );
            assert!(
                chunk.heading_path.contains("2026년 세부 예산 편성 내역"),
                "missing table caption in {:?}",
                chunk.heading_path
            );
            assert!(chunk.text.starts_with(&format!("{}\n", chunk.heading_path)));
            assert!(
                tokens_upper(&chunk.text) <= 512,
                "exceeded cap: {}",
                tokens_upper(&chunk.text)
            );
            let lines: Vec<&str> = chunk.text.lines().collect();
            let header_count = lines.iter().filter(|&&l| l == header).count();
            let sep_count = lines.iter().filter(|&&l| l == separator).count();
            let data_rows: Vec<&&str> = lines
                .iter()
                .filter(|&&l| l.starts_with("| ") && l != header)
                .collect();
            assert_eq!(header_count, 1, "chunk header count: {:?}", chunk.text);
            assert_eq!(sep_count, 1, "chunk separator count: {:?}", chunk.text);
            assert!(
                !data_rows.is_empty(),
                "orphan header chunk: {:?}",
                chunk.text
            );
            for line in data_rows {
                let marker = "외부전문가활용비_";
                let pos = line.find(marker).expect("row marker");
                let num: usize = line[pos + marker.len()..]
                    .split_whitespace()
                    .next()
                    .expect("row id")
                    .parse()
                    .expect("parse row id");
                seen[num] += 1;
            }
        }
        for (row, &count) in seen.iter().enumerate().skip(1) {
            assert_eq!(count, 1, "row {row} appeared {count} times");
        }
    }

    #[test]
    fn wide_korean_table_header_over_half_budget_is_preserved_on_every_chunk() {
        let cols: Vec<String> = (1..=25)
            .map(|i| format!("예산항목명칭컬럼{i:02}"))
            .collect();
        let header = format!("| {} |", cols.join(" | "));
        let separator = format!("|{}|", vec!["---"; cols.len()].join("|"));
        let header_block = format!("{header}\n{separator}\n");
        let header_tokens = tokens_upper(&header_block);
        let budget = (header_tokens * 100) / 62;
        assert!(
            header_tokens * 2 > budget,
            "header ({header_tokens}) must exceed half of budget ({budget})"
        );
        assert!(
            header_tokens * 100 < budget * 75,
            "header ({header_tokens}) should be under 75% of budget ({budget})"
        );

        let mut doc = header_block.clone();
        for row in 1..=80 {
            let vals: Vec<String> = (1..=25).map(|c| format!("r{row}c{c}")).collect();
            doc.push_str(&format!("| {} |\n", vals.join(" | ")));
        }

        let chunks = LineCdcChunker::new(budget)
            .chunk(&doc, "wide.xlsx.md")
            .expect("chunk wide table");
        assert!(
            chunks.len() > 5,
            "expected many chunks, got {}",
            chunks.len()
        );

        let mut seen = vec![0usize; 81];
        for chunk in &chunks {
            assert!(
                tokens_upper(&chunk.text) <= budget,
                "{} > {budget}",
                tokens_upper(&chunk.text)
            );
            let lines: Vec<&str> = chunk.text.lines().collect();
            assert_eq!(
                lines.iter().filter(|&&l| l == header).count(),
                1,
                "wide header missing or duplicated: {:?}",
                &chunk.text[..chunk.text.len().min(200)]
            );
            assert_eq!(
                lines.iter().filter(|&&l| l == separator).count(),
                1,
                "wide separator missing or duplicated"
            );
            let data_lines: Vec<&&str> = lines.iter().filter(|&&l| l.starts_with("| r")).collect();
            assert!(!data_lines.is_empty(), "orphan wide header chunk");
            for line in data_lines {
                let id_str = line
                    .strip_prefix("| r")
                    .expect("prefix")
                    .split('c')
                    .next()
                    .expect("row id");
                let id: usize = id_str.parse().expect("parse id");
                seen[id] += 1;
            }
        }
        for (row, &count) in seen.iter().enumerate().skip(1) {
            assert_eq!(count, 1, "row {row} appeared {count} times");
        }
    }

    #[test]
    fn table_after_prose_near_chunk_boundary_never_orphans_header() {
        let budget = 320;
        let header = "| 번호 | 부서명 | 항목명칭 | 편성금액 | 비고란 |";
        let separator = "|---|---|---|---|---|";
        let mut table = format!("{header}\n{separator}\n");
        for row in 1..=20 {
            table.push_str(&format!(
                "| {row} | 재무팀 | 항목_{row} | {} | 정상 |\n",
                row * 100
            ));
        }

        for prose_lines in 1..=25 {
            let mut doc = String::new();
            for i in 0..prose_lines {
                doc.push_str(&format!("머리말 문장 {i}번 예산 검토 결과 안내입니다.\n"));
            }
            doc.push('\n');
            doc.push_str(&table);

            let chunks = LineCdcChunker::new(budget)
                .chunk(&doc, "boundary.md")
                .expect("chunk");
            let mut seen = [0usize; 21];
            for chunk in &chunks {
                assert!(tokens_upper(&chunk.text) <= budget);
                let lines: Vec<&str> = chunk.text.lines().collect();
                let header_count = lines.iter().filter(|&&l| l == header).count();
                let sep_count = lines.iter().filter(|&&l| l == separator).count();
                let data_rows: Vec<&&str> =
                    lines.iter().filter(|&&l| l.contains("항목_")).collect();
                if header_count > 0 || sep_count > 0 || !data_rows.is_empty() {
                    assert_eq!(
                        header_count, 1,
                        "prose_lines={prose_lines}: {:?}",
                        chunk.text
                    );
                    assert_eq!(sep_count, 1, "prose_lines={prose_lines}: {:?}", chunk.text);
                    assert!(
                        !data_rows.is_empty(),
                        "orphan header for prose_lines={prose_lines}: {:?}",
                        chunk.text
                    );
                    let header_pos = chunk.text.find(header).expect("header");
                    let first_row_pos = chunk.text.find("항목_").expect("row");
                    assert!(header_pos < first_row_pos);
                }
                for line in data_rows {
                    let pos = line.find("항목_").expect("marker");
                    let num: usize = line[pos + "항목_".len()..]
                        .split_whitespace()
                        .next()
                        .expect("id")
                        .parse()
                        .expect("parse");
                    seen[num] += 1;
                }
            }
            for (row, &count) in seen.iter().enumerate().skip(1) {
                assert_eq!(
                    count, 1,
                    "prose_lines={prose_lines} row {row} count={count}"
                );
            }
        }
    }

    #[test]
    fn escaped_pipes_and_compact_gfm_separators_are_handled_cleanly() {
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

        assert!(is_table_line("| A \\| B | C |"));
        assert!(!is_table_line("| A \\| B"));
        assert!(is_table_line("| A \\\\|"));

        let header = "| 키 | 설명 | 값 |";
        let separator = "|:---|---:|:---:|";
        let mut doc = format!("{header}\n{separator}\n");
        for row in 1..=120 {
            doc.push_str(&format!("| k{row} | 좌측 \\| 우측 {row} | v{row} |\n"));
        }

        let chunks = LineCdcChunker::new(256)
            .chunk(&doc, "escaped.md")
            .expect("chunk escaped");
        assert!(chunks.len() > 3);
        let mut seen = vec![0usize; 121];
        for chunk in &chunks {
            assert!(tokens_upper(&chunk.text) <= 256);
            let lines: Vec<&str> = chunk.text.lines().collect();
            assert_eq!(lines.iter().filter(|&&l| l == header).count(), 1);
            assert_eq!(lines.iter().filter(|&&l| l == separator).count(), 1);
            let rows: Vec<&&str> = lines.iter().filter(|&&l| l.starts_with("| k")).collect();
            assert!(!rows.is_empty());
            for line in rows {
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
    fn overlong_single_table_row_repeats_header_on_every_piece_within_budget() {
        let budget = 200;
        let header = "| 번호 | 내용 |";
        let separator = "|---|---|";
        let long_cell = "예산 세부 항목 설명입니다. ".repeat(40);
        let doc =
            format!("{header}\n{separator}\n| 1 | 시작행 |\n| 2 | {long_cell} |\n| 3 | 종료행 |\n");

        let chunks = LineCdcChunker::new(budget)
            .chunk(&doc, "long_row.md")
            .expect("chunk overlong row");
        assert!(
            chunks.len() >= 3,
            "expected split chunks, got {}",
            chunks.len()
        );

        let mut total_phrase = 0usize;
        for chunk in &chunks {
            assert!(
                tokens_upper(&chunk.text) <= budget,
                "{} > {budget}: {:?}",
                tokens_upper(&chunk.text),
                chunk.text
            );
            let lines: Vec<&str> = chunk.text.lines().collect();
            assert_eq!(lines.iter().filter(|&&l| l == header).count(), 1);
            assert_eq!(lines.iter().filter(|&&l| l == separator).count(), 1);
            assert!(lines.len() >= 3, "orphan header chunk: {:?}", chunk.text);
            total_phrase += chunk.text.matches("예산 세부 항목 설명입니다.").count();
        }
        assert_eq!(total_phrase, 40);
        assert!(chunks.iter().any(|c| c.text.contains("시작행")));
        assert!(chunks.iter().any(|c| c.text.contains("종료행")));
    }

    #[test]
    fn adjacent_tables_stay_in_separate_chunks_with_one_header_each() {
        let doc = "| A | B |\n|---|---|\n| 1 | 2 |\n\n| C | D |\n|---|---|\n| 3 | 4 |\n| E | F |\n|---|---|\n| 5 | 6 |\n";
        let chunks = LineCdcChunker::new(1000)
            .chunk(doc, "multi.md")
            .expect("chunk adjacent tables");

        assert_eq!(chunks.len(), 3, "chunks: {chunks:?}");
        assert!(chunks[0].text.contains("| A | B |") && !chunks[0].text.contains("| C | D |"));
        assert!(chunks[1].text.contains("| C | D |") && !chunks[1].text.contains("| E | F |"));
        assert!(chunks[2].text.contains("| E | F |") && !chunks[2].text.contains("| C | D |"));
    }
}
