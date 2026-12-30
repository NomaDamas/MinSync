use crate::error::{MinSyncError, Result};
use jieba_rs::Jieba;
use lindera::dictionary::{load_dictionary, Lattice};
use lindera::mode::{Mode, Penalty};
use lindera::segmenter::Segmenter;
use lindera::tokenizer::Tokenizer as LinderaTokenizer;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;

const KOREAN_WORD_CACHE_MAX_ENTRIES: usize = 16_384;
const KOREAN_WORD_CACHE_MAX_BYTES: usize = 64;

thread_local! {
    static LINDERA_LATTICE: RefCell<Lattice> = RefCell::new(Lattice::default());
    static KOREAN_WORD_CACHE: RefCell<HashMap<String, Vec<String>>> = RefCell::new(HashMap::new());
}

pub const SUPPORTED_LANGUAGES: &[&str] = &["multilingual", "simple", "ko", "ja", "zh", "ar"];

pub const DEFAULT_LANGUAGE: &str = "multilingual";

pub fn validate_language(language: &str) -> Result<()> {
    if SUPPORTED_LANGUAGES.contains(&language) {
        Ok(())
    } else {
        Err(MinSyncError::Config(format!(
            "unsupported BM25 language {language:?}; use multilingual, simple, ko, ja, zh, or ar"
        )))
    }
}

pub fn tokenize(text: &str, language: &str) -> Result<Vec<String>> {
    validate_language(language)?;
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    match language {
        "simple" => Ok(simple_tokens(text)),
        "ko" => korean_tokens(text),
        "ja" => japanese_tokens(text),
        "zh" => Ok(chinese_tokens(text)),
        "ar" => Ok(arabic_tokens(text)),
        "multilingual" => multilingual_tokens(text),
        _ => unreachable!(),
    }
}

pub fn tokenize_to_string(text: &str, language: &str) -> Result<String> {
    Ok(tokenize(text, language)?.join(" "))
}

fn simple_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| {
        c.is_whitespace() || (c.is_ascii_punctuation() && c != '_' && c != '-' && c != '.')
    }) {
        let trimmed = raw.trim_matches(|c: char| !c.is_alphanumeric());
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_lowercase();
        let has_sep = lower.contains(['_', '-', '.']);
        out.push(lower.clone());
        if has_sep {
            for part in lower.split(['_', '-', '.']) {
                if !part.is_empty() && part != lower {
                    out.push(part.to_string());
                }
            }
        }
    }
    out
}

fn ko_tokenizer() -> Result<&'static LinderaTokenizer> {
    static TOKENIZER: OnceLock<std::result::Result<LinderaTokenizer, String>> = OnceLock::new();
    TOKENIZER
        .get_or_init(|| {
            load_dictionary("embedded://ko-dic")
                .map(|dictionary| {
                    LinderaTokenizer::new(Segmenter::new(
                        Mode::Decompose(Penalty::default()),
                        dictionary,
                        None,
                    ))
                })
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|error| MinSyncError::Config(format!("initialize Korean tokenizer: {error}")))
}

fn ja_tokenizer() -> Result<&'static LinderaTokenizer> {
    static TOKENIZER: OnceLock<std::result::Result<LinderaTokenizer, String>> = OnceLock::new();
    TOKENIZER
        .get_or_init(|| {
            load_dictionary("embedded://ipadic")
                .map(|dictionary| {
                    LinderaTokenizer::new(Segmenter::new(
                        Mode::Decompose(Penalty::default()),
                        dictionary,
                        None,
                    ))
                })
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|error| MinSyncError::Config(format!("initialize Japanese tokenizer: {error}")))
}

fn zh_tokenizer() -> &'static Jieba {
    static TOKENIZER: OnceLock<Jieba> = OnceLock::new();
    TOKENIZER.get_or_init(Jieba::new)
}

fn is_meaningful_token(s: &str) -> bool {
    !s.is_empty() && s.chars().any(|c| c.is_alphanumeric())
}

fn is_korean_content_pos(pos: &str) -> bool {
    pos.starts_with('N')
        || pos.starts_with("VV")
        || pos.starts_with("VA")
        || pos.starts_with("XR")
        || pos.starts_with("SL")
        || pos.starts_with("SH")
        || pos.starts_with("SN")
        || pos.starts_with("MAG")
        || pos == "UNKNOWN"
}

fn lindera_tokenize(
    tokenizer: &LinderaTokenizer,
    text: &str,
    label: &str,
    korean_content_only: bool,
) -> Result<Vec<String>> {
    LINDERA_LATTICE.with(|cell| {
        let mut lattice = cell.borrow_mut();
        let tokens = tokenizer
            .tokenize_with_lattice(text, &mut lattice)
            .map_err(|error| MinSyncError::Config(format!("tokenize {label} text: {error}")))?;
        let mut out = Vec::with_capacity(tokens.len());
        for mut token in tokens {
            if korean_content_only {
                let pos = token.get_detail(0).unwrap_or("");
                if !is_korean_content_pos(pos) {
                    continue;
                }
            }
            let surface = token.surface.trim();
            if is_meaningful_token(surface) {
                out.push(surface.to_lowercase());
            }
        }
        Ok(out)
    })
}

fn korean_segment_tokens(buf: &str, out: &mut Vec<String>) -> Result<()> {
    if buf.len() <= KOREAN_WORD_CACHE_MAX_BYTES {
        let cached = KOREAN_WORD_CACHE.with(|cell| {
            let cache = cell.borrow();
            if let Some(tokens) = cache.get(buf) {
                out.extend(tokens.iter().cloned());
                true
            } else {
                false
            }
        });
        if cached {
            return Ok(());
        }
        let tokens = lindera_tokenize(ko_tokenizer()?, buf, "Korean", true)?;
        KOREAN_WORD_CACHE.with(|cell| {
            let mut cache = cell.borrow_mut();
            if cache.len() >= KOREAN_WORD_CACHE_MAX_ENTRIES {
                cache.clear();
            }
            cache.insert(buf.to_string(), tokens.clone());
        });
        out.extend(tokens);
        return Ok(());
    }
    out.extend(lindera_tokenize(ko_tokenizer()?, buf, "Korean", true)?);
    Ok(())
}

fn korean_tokens(text: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut run_start = 0usize;
    let mut run_is_hangul: Option<bool> = None;

    for (idx, ch) in text.char_indices() {
        let hangul = is_hangul(ch);
        match run_is_hangul {
            Some(prev) if prev == hangul => {}
            Some(prev) => {
                let slice = &text[run_start..idx];
                if prev {
                    korean_segment_tokens(slice, &mut out)?;
                } else {
                    out.extend(simple_tokens(slice));
                }
                run_start = idx;
                run_is_hangul = Some(hangul);
            }
            None => {
                run_start = idx;
                run_is_hangul = Some(hangul);
            }
        }
    }
    if let Some(prev) = run_is_hangul {
        let slice = &text[run_start..];
        if prev {
            korean_segment_tokens(slice, &mut out)?;
        } else {
            out.extend(simple_tokens(slice));
        }
    }
    Ok(out)
}

fn japanese_tokens(text: &str) -> Result<Vec<String>> {
    lindera_tokenize(ja_tokenizer()?, text, "Japanese", false)
}

fn chinese_tokens(text: &str) -> Vec<String> {
    let jieba = zh_tokenizer();
    jieba
        .cut_for_search(text, true)
        .into_iter()
        .map(|token| token.word.trim())
        .filter(|s| is_meaningful_token(s))
        .map(str::to_lowercase)
        .collect()
}

fn arabic_tokens(text: &str) -> Vec<String> {
    const PREFIXES: &[&str] = &[
        "وال", "فال", "بال", "كال", "لال", "ال", "لل", "و", "ف", "ب", "ك", "ل",
    ];
    const SUFFIXES: &[&str] = &["ها", "ان", "ات", "ون", "ين", "يه", "ية", "ه", "ة", "ي"];
    let mut tokens = Vec::new();
    for word in text.split(|c: char| !c.is_alphanumeric()) {
        if word.is_empty() {
            continue;
        }
        let word = word.to_lowercase();
        tokens.push(word.clone());
        if word.chars().any(is_arabic) {
            let mut stem = word.clone();
            for prefix in PREFIXES {
                if let Some(rest) = stem.strip_prefix(prefix) {
                    if rest.chars().count() >= 2 {
                        stem = rest.to_string();
                        break;
                    }
                }
            }
            for suffix in SUFFIXES {
                if stem.ends_with(suffix) && stem.chars().count() > suffix.chars().count() + 1 {
                    stem.truncate(stem.len() - suffix.len());
                    break;
                }
            }
            if stem != word {
                tokens.push(stem);
            }
        }
    }
    tokens
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Script {
    Hangul,
    Kana,
    Han,
    Arabic,
    Other,
}

fn is_hangul(c: char) -> bool {
    matches!(
        c as u32,
        0xAC00..=0xD7AF
        | 0x1100..=0x11FF
        | 0x3130..=0x318F
        | 0xA960..=0xA97F
        | 0xD7B0..=0xD7FF
    )
}

fn is_kana(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x309F
        | 0x30A0..=0x30FF
        | 0x31F0..=0x31FF
        | 0xFF66..=0xFF9F
    )
}

fn is_han(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF
        | 0x3400..=0x4DBF
        | 0xF900..=0xFAFF
        | 0x20000..=0x2A6DF
    )
}

fn is_arabic(c: char) -> bool {
    matches!(
        c as u32,
        0x0600..=0x06FF
        | 0x0750..=0x077F
        | 0x08A0..=0x08FF
        | 0xFB50..=0xFDFF
        | 0xFE70..=0xFEFF
    )
}

fn classify_char(c: char) -> Script {
    if is_hangul(c) {
        Script::Hangul
    } else if is_kana(c) {
        Script::Kana
    } else if is_han(c) {
        Script::Han
    } else if is_arabic(c) {
        Script::Arabic
    } else {
        Script::Other
    }
}

fn multilingual_tokens(text: &str) -> Result<Vec<String>> {
    let mut has_hangul = false;
    let mut has_kana = false;
    for ch in text.chars() {
        if is_hangul(ch) {
            has_hangul = true;
        } else if is_kana(ch) {
            has_kana = true;
        }
        if has_hangul && has_kana {
            break;
        }
    }

    let mut out = Vec::new();
    let mut run_start = 0usize;
    let mut current_script: Option<Script> = None;

    let flush = |script: Script, buf: &str, out: &mut Vec<String>| -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        match script {
            Script::Hangul => {
                korean_segment_tokens(buf, out)?;
            }
            Script::Kana => {
                out.extend(lindera_tokenize(ja_tokenizer()?, buf, "Japanese", false)?);
            }
            Script::Han => {
                if has_hangul && !has_kana {
                    korean_segment_tokens(buf, out)?;
                } else if has_kana && !has_hangul {
                    out.extend(lindera_tokenize(ja_tokenizer()?, buf, "Japanese", false)?);
                } else {
                    let zh = chinese_tokens(buf);
                    let ja = lindera_tokenize(ja_tokenizer()?, buf, "Japanese", false)?;
                    if zh == ja {
                        out.extend(zh);
                    } else {
                        out.extend(zh.iter().cloned());
                        for token in ja {
                            if !zh.contains(&token) {
                                out.push(token);
                            }
                        }
                    }
                }
            }
            Script::Arabic => {
                out.extend(arabic_tokens(buf));
            }
            Script::Other => {
                out.extend(simple_tokens(buf));
            }
        }
        Ok(())
    };

    for (idx, ch) in text.char_indices() {
        let script = classify_char(ch);
        match current_script {
            Some(prev) if prev == script => {}
            Some(prev) => {
                flush(prev, &text[run_start..idx], &mut out)?;
                run_start = idx;
                current_script = Some(script);
            }
            None => {
                run_start = idx;
                current_script = Some(script);
            }
        }
    }
    if let Some(prev) = current_script {
        flush(prev, &text[run_start..], &mut out)?;
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_validation_accepts_known_and_rejects_unknown() {
        for lang in SUPPORTED_LANGUAGES {
            assert!(validate_language(lang).is_ok(), "{lang} should be valid");
        }
        assert!(validate_language("klingon").is_err());
    }

    #[test]
    fn korean_splits_compound_and_particles() {
        let tokens = tokenize("아버지가방에들어가신다", "ko").expect("ko tokenize");
        assert!(
            tokens.contains(&"아버지".to_string()),
            "expected 아버지 in {tokens:?}"
        );
        assert!(
            tokens.contains(&"방".to_string()),
            "expected 방 in {tokens:?}"
        );

        let refund = tokenize("환불정책과배송안내입니다", "ko").expect("ko tokenize");
        assert!(refund.contains(&"환불".to_string()), "{refund:?}");
        assert!(refund.contains(&"정책".to_string()), "{refund:?}");
        assert!(refund.contains(&"배송".to_string()), "{refund:?}");
        assert!(refund.contains(&"안내".to_string()), "{refund:?}");
        assert!(
            !refund.contains(&"과".to_string()),
            "particle 과 should be filtered: {refund:?}"
        );
        assert!(
            !tokens.contains(&"가".to_string()),
            "particle 가 should be filtered: {tokens:?}"
        );
        assert!(
            !tokens.contains(&"에".to_string()),
            "particle 에 should be filtered: {tokens:?}"
        );
    }

    #[test]
    fn japanese_splits_compounds_and_kana() {
        let tokens = tokenize("関西国際空港限定トートバッグ", "ja").expect("ja tokenize");
        assert!(tokens.contains(&"関西".to_string()), "{tokens:?}");
        assert!(tokens.contains(&"空港".to_string()), "{tokens:?}");
    }

    #[test]
    fn chinese_splits_sentences() {
        let tokens = tokenize("我们中出了一个叛徒", "zh").expect("zh tokenize");
        assert!(tokens.contains(&"我们".to_string()), "{tokens:?}");
        assert!(tokens.contains(&"叛徒".to_string()), "{tokens:?}");
    }

    #[test]
    fn arabic_stems_prefixes_and_suffixes() {
        let tokens = tokenize("والكتاب في المدرسة", "ar").expect("ar tokenize");
        assert!(tokens.contains(&"كتاب".to_string()), "{tokens:?}");
    }

    #[test]
    fn simple_preserves_and_splits_identifiers() {
        let tokens = tokenize("Error ERR_404 in user-service.v2", "simple").expect("simple");
        assert!(tokens.contains(&"err_404".to_string()), "{tokens:?}");
        assert!(tokens.contains(&"err".to_string()), "{tokens:?}");
        assert!(tokens.contains(&"404".to_string()), "{tokens:?}");
        assert!(
            tokens.contains(&"user-service.v2".to_string()),
            "{tokens:?}"
        );
        assert!(tokens.contains(&"service".to_string()), "{tokens:?}");
    }

    #[test]
    fn multilingual_handles_mixed_en_ko_ja_zh_ar_in_one_document() {
        let text = "MinSync ERR_404 환불정책과배송안내 関西国際空港限定トートバッグ 我们中出了一个叛徒 والكتاب";
        let tokens = tokenize(text, "multilingual").expect("multilingual tokenize");
        for expected in [
            "minsync", "err_404", "환불", "정책", "배송", "関西", "空港", "我们", "叛徒", "كتاب",
        ] {
            assert!(
                tokens.contains(&expected.to_string()),
                "missing {expected:?} in {tokens:?}"
            );
        }
    }

    #[test]
    fn multilingual_pure_kanji_query_matches_kana_kanji_japanese_doc() {
        let doc_tokens = tokenize("関西国際空港で限定品を買う", "multilingual").unwrap();
        let query_tokens = tokenize("関西国際空港", "multilingual").unwrap();
        assert!(
            query_tokens.iter().any(|t| doc_tokens.contains(t)),
            "query {query_tokens:?} should overlap doc {doc_tokens:?}"
        );
    }

    #[test]
    fn korean_cache_and_lattice_reuse_match_direct_tokenization() {
        let sample = "환불정책과배송안내입니다 환불정책과배송안내입니다 아버지가방에들어가신다";
        let first = tokenize(sample, "ko").unwrap();
        let second = tokenize(sample, "ko").unwrap();
        let multi = tokenize(sample, "multilingual").unwrap();
        assert_eq!(first, second);
        assert_eq!(first, multi);
    }

    #[test]
    fn multilingual_korean_doc_with_hanja_retains_hanja_tokens() {
        let doc_tokens = tokenize("대한민국(大韓民國) 全 5권 정책안내", "multilingual").unwrap();
        assert!(
            doc_tokens.contains(&"대한민국".to_string()),
            "{doc_tokens:?}"
        );
        assert!(doc_tokens.contains(&"全".to_string()), "{doc_tokens:?}");
        assert!(doc_tokens.contains(&"정책".to_string()), "{doc_tokens:?}");
        assert!(
            doc_tokens.iter().any(|token| token.contains('韓')),
            "expected Hanja token in {doc_tokens:?}"
        );
    }
}
