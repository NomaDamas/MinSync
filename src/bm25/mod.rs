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

    let n = docs.len() as u64;
    let total_len: u64 = docs.iter().map(|(_, tokens)| tokens.len() as u64).sum();
    if total_len == 0 {
        return Vec::new();
    }
    let avg_dl = (total_len as f64 / n as f64) as f32;

    let mut df: HashMap<&str, u32> = HashMap::with_capacity(query_tf.len());
    let mut doc_matches: Vec<(usize, Vec<(&str, u32)>)> = Vec::new();

    for (idx, (_, tokens)) in docs.iter().enumerate() {
        if tokens.is_empty() {
            continue;
        }
        let mut counts: HashMap<&str, u32> = HashMap::new();
        for token in tokens {
            if let Some((&qterm, _)) = query_tf.get_key_value(token.as_str()) {
                *counts.entry(qterm).or_insert(0) += 1;
            }
        }
        if !counts.is_empty() {
            for &term in counts.keys() {
                *df.entry(term).or_insert(0) += 1;
            }
            let mut entries: Vec<(&str, u32)> = counts.into_iter().collect();
            entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
            doc_matches.push((idx, entries));
        }
    }

    let mut top = TopK::new(topk);
    for (idx, entries) in doc_matches {
        let doc_len = docs[idx].1.len() as u32;
        let mut score = 0.0f32;
        for (term, tf) in entries {
            let term_df = df[term];
            let qtf = query_tf[term] as f32;
            let term_idf = idf(n, term_df);
            score += qtf * term_idf * bm25_tf_component(tf, doc_len, avg_dl, DEFAULT_K1, DEFAULT_B);
        }
        top.offer(score, &docs[idx].0);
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
