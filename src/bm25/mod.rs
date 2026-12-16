pub mod inverted;
pub mod tokenizer;

use crate::sparse::TopK;
use std::collections::HashMap;

pub const DEFAULT_K1: f32 = 1.2;

pub const DEFAULT_B: f32 = 0.75;

#[inline]
pub fn idf(doc_count: u64, doc_freq: u32) -> f32 {
    let n = doc_count as f64;
    let df = doc_freq as f64;
    (1.0 + (n - df + 0.5) / (df + 0.5)).ln() as f32
}

#[inline]
pub fn bm25_tf_component(tf: u32, doc_len: u32, avg_doc_len: f32, k1: f32, b: f32) -> f32 {
    let tf = tf as f32;
    let dl = doc_len as f32;
    let denom = tf + k1 * (1.0 - b + b * (dl / avg_doc_len));
    (tf * (k1 + 1.0)) / denom
}

pub fn term_frequencies(tokens: &[String]) -> (Vec<(String, u32)>, u32) {
    let mut counts: HashMap<&str, u32> = HashMap::new();
    for token in tokens {
        *counts.entry(token.as_str()).or_insert(0) += 1;
    }
    let mut pairs: Vec<(String, u32)> = counts
        .into_iter()
        .map(|(term, tf)| (term.to_string(), tf))
        .collect();
    pairs.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let doc_len = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
    (pairs, doc_len)
}

struct MatchedDoc {
    doc_id: String,
    doc_len: u32,
    term_tfs: Vec<(usize, u32)>,
}

pub struct Bm25ScanScorer<'a> {
    query_terms: Vec<(&'a str, u32)>,
    term_index: HashMap<&'a str, usize>,
    df: Vec<u32>,
    counts: Vec<u32>,
    touched: Vec<usize>,
    total_docs: u64,
    total_len: u64,
    matches: Vec<MatchedDoc>,
}

impl<'a> Bm25ScanScorer<'a> {
    pub fn new(query_tokens: &'a [String]) -> Self {
        let mut query_tf: HashMap<&'a str, u32> = HashMap::new();
        for token in query_tokens {
            *query_tf.entry(token.as_str()).or_insert(0) += 1;
        }
        let mut query_terms: Vec<(&'a str, u32)> = query_tf.into_iter().collect();
        query_terms.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let mut term_index = HashMap::with_capacity(query_terms.len());
        for (slot, &(term, _)) in query_terms.iter().enumerate() {
            term_index.insert(term, slot);
        }
        let term_count = query_terms.len();
        Self {
            query_terms,
            term_index,
            df: vec![0; term_count],
            counts: vec![0; term_count],
            touched: Vec::with_capacity(term_count),
            total_docs: 0,
            total_len: 0,
            matches: Vec::new(),
        }
    }

    pub fn is_empty_query(&self) -> bool {
        self.query_terms.is_empty()
    }

    pub fn observe_tokens<I, S>(&mut self, doc_id: &str, tokens: I)
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.total_docs += 1;
        if self.query_terms.is_empty() {
            return;
        }
        let mut doc_len = 0u64;
        self.touched.clear();
        for token in tokens {
            doc_len += 1;
            if let Some(&slot) = self.term_index.get(token.as_ref()) {
                if self.counts[slot] == 0 {
                    self.touched.push(slot);
                }
                self.counts[slot] = self.counts[slot].saturating_add(1);
            }
        }
        self.total_len = self.total_len.saturating_add(doc_len);
        if !self.touched.is_empty() {
            self.touched.sort_unstable();
            let mut term_tfs = Vec::with_capacity(self.touched.len());
            for &slot in &self.touched {
                self.df[slot] = self.df[slot].saturating_add(1);
                term_tfs.push((slot, self.counts[slot]));
                self.counts[slot] = 0;
            }
            self.matches.push(MatchedDoc {
                doc_id: doc_id.to_string(),
                doc_len: u32::try_from(doc_len).unwrap_or(u32::MAX),
                term_tfs,
            });
        }
    }

    pub fn finish(self, topk: usize) -> Vec<(f32, String)> {
        if topk == 0 || self.query_terms.is_empty() || self.total_docs == 0 || self.total_len == 0 {
            return Vec::new();
        }
        let avg_dl = (self.total_len as f64 / self.total_docs as f64) as f32;
        let idfs: Vec<f32> = self
            .df
            .iter()
            .map(|&term_df| {
                if term_df == 0 {
                    0.0
                } else {
                    idf(self.total_docs, term_df)
                }
            })
            .collect();
        let mut top = TopK::new(topk);
        for matched in &self.matches {
            let mut score = 0.0f32;
            for &(slot, tf) in &matched.term_tfs {
                let qtf = self.query_terms[slot].1 as f32;
                score += qtf
                    * idfs[slot]
                    * bm25_tf_component(tf, matched.doc_len, avg_dl, DEFAULT_K1, DEFAULT_B);
            }
            top.offer(score, &matched.doc_id);
        }
        top.into_sorted()
    }
}

pub fn score_bm25_scan(
    query_tokens: &[String],
    docs: &[(String, Vec<String>)],
    topk: usize,
) -> Vec<(f32, String)> {
    if topk == 0 || query_tokens.is_empty() || docs.is_empty() {
        return Vec::new();
    }
    let mut scorer = Bm25ScanScorer::new(query_tokens);
    for (id, tokens) in docs {
        scorer.observe_tokens(id, tokens.iter().map(String::as_str));
    }
    scorer.finish(topk)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idf_is_positive_and_monotonically_decreasing_with_df() {
        let rare = idf(100, 1);
        let medium = idf(100, 10);
        let common = idf(100, 90);
        assert!(rare > medium);
        assert!(medium > common);
        assert!(common > 0.0);
    }

    #[test]
    fn bm25_scan_ranks_exact_and_higher_tf_documents_first() {
        let docs = vec![
            (
                "d1".to_string(),
                vec!["rust".into(), "search".into(), "engine".into()],
            ),
            (
                "d2".to_string(),
                vec!["rust".into(), "rust".into(), "search".into(), "bm25".into()],
            ),
            (
                "d3".to_string(),
                vec!["python".into(), "web".into(), "framework".into()],
            ),
        ];
        let query = vec!["rust".to_string(), "bm25".to_string()];
        let ranked = score_bm25_scan(&query, &docs, 10);
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].1, "d2");
        assert_eq!(ranked[1].1, "d1");
        assert!(ranked[0].0 > ranked[1].0);
    }

    #[test]
    fn bm25_scan_respects_document_length_normalization() {
        let short = vec!["zebra".into(), "apple".into()];
        let mut long = vec!["zebra".into()];
        for i in 0..50 {
            long.push(format!("filler{i}"));
        }
        let docs = vec![("long".to_string(), long), ("short".to_string(), short)];
        let ranked = score_bm25_scan(&["zebra".to_string()], &docs, 10);
        assert_eq!(ranked[0].1, "short");
        assert_eq!(ranked[1].1, "long");
        assert!(ranked[0].0 > ranked[1].0);
    }

    #[test]
    fn bm25_streaming_scorer_matches_batch_scoring_with_duplicate_query_terms() {
        let query = vec![
            "alpha".to_string(),
            "beta".to_string(),
            "alpha".to_string(),
        ];
        let docs = vec![
            (
                "d1".to_string(),
                vec!["alpha".into(), "gamma".into(), "delta".into()],
            ),
            (
                "d2".to_string(),
                vec!["alpha".into(), "beta".into(), "beta".into()],
            ),
            ("d3".to_string(), vec!["omega".into(), "psi".into()]),
            ("d4".to_string(), Vec::new()),
        ];
        let batch = score_bm25_scan(&query, &docs, 10);
        let mut streaming = Bm25ScanScorer::new(&query);
        for (id, tokens) in &docs {
            streaming.observe_tokens(id, tokens.iter().map(String::as_str));
        }
        assert_eq!(streaming.finish(10), batch);
    }
}
