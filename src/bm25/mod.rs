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

pub fn score_bm25_scan(
    query_tokens: &[String],
    docs: &[(String, Vec<String>)],
    topk: usize,
) -> Vec<(f32, String)> {
    if topk == 0 || query_tokens.is_empty() || docs.is_empty() {
        return Vec::new();
    }
    let mut query_tf: HashMap<&str, u32> = HashMap::new();
    for token in query_tokens {
        *query_tf.entry(token.as_str()).or_insert(0) += 1;
    }
    let mut query_terms: Vec<(&str, u32)> = query_tf.into_iter().collect();
    query_terms.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let mut term_index = HashMap::with_capacity(query_terms.len());
    for (slot, &(term, _)) in query_terms.iter().enumerate() {
        term_index.insert(term, slot);
    }

    let term_count = query_terms.len();
    let mut df = vec![0u32; term_count];
    let mut counts = vec![0u32; term_count];
    let mut touched = Vec::with_capacity(term_count);
    let mut total_len = 0u64;
    type MatchedTermCounts<'a> = (&'a str, u32, Vec<(usize, u32)>);
    let mut matches: Vec<MatchedTermCounts<'_>> = Vec::new();

    for (id, tokens) in docs {
        let doc_len = tokens.len() as u64;
        total_len = total_len.saturating_add(doc_len);
        touched.clear();
        for token in tokens {
            if let Some(&slot) = term_index.get(token.as_str()) {
                if counts[slot] == 0 {
                    touched.push(slot);
                }
                counts[slot] = counts[slot].saturating_add(1);
            }
        }
        if !touched.is_empty() {
            touched.sort_unstable();
            let mut term_tfs = Vec::with_capacity(touched.len());
            for &slot in &touched {
                df[slot] = df[slot].saturating_add(1);
                term_tfs.push((slot, counts[slot]));
                counts[slot] = 0;
            }
            matches.push((
                id.as_str(),
                u32::try_from(doc_len).unwrap_or(u32::MAX),
                term_tfs,
            ));
        }
    }

    let total_docs = docs.len() as u64;
    if total_len == 0 {
        return Vec::new();
    }
    let avg_dl = (total_len as f64 / total_docs as f64) as f32;
    let idfs: Vec<f32> = df
        .iter()
        .map(|&term_df| {
            if term_df == 0 {
                0.0
            } else {
                idf(total_docs, term_df)
            }
        })
        .collect();
    let mut top = TopK::new(topk);
    for (doc_id, doc_len, term_tfs) in &matches {
        let mut score = 0.0f32;
        for &(slot, tf) in term_tfs {
            let qtf = query_terms[slot].1 as f32;
            score +=
                qtf * idfs[slot] * bm25_tf_component(tf, *doc_len, avg_dl, DEFAULT_K1, DEFAULT_B);
        }
        top.offer(score, doc_id);
    }
    top.into_sorted()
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
}
