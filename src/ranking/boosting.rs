use std::collections::{HashMap, HashSet};
use std::path::Path;

use once_cell::sync::Lazy;
use regex::Regex;

use crate::graph::is_entry_point;
use crate::tokens::split_identifier;
use crate::types::Chunk;

static SYMBOL_QUERY_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(concat!(
        r"^(?:",
        r"[A-Za-z_][A-Za-z0-9_]*(?:(?:::|\\|->|\.)[A-Za-z_][A-Za-z0-9_]*)+",
        r"|_[A-Za-z0-9_]*",
        r"|[A-Za-z][A-Za-z0-9]*[A-Z_][A-Za-z0-9_]*",
        r"|[A-Z][A-Za-z0-9]*",
        r")$",
    ))
    .unwrap()
});

static EMBEDDED_SYMBOL_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(concat!(
        r"\b(?:",
        r"[A-Z][a-z][a-zA-Z0-9]*[A-Z][a-zA-Z0-9]*",
        r"|[a-z][a-zA-Z0-9]*[A-Z][a-zA-Z0-9]+",
        r")\b",
    ))
    .unwrap()
});

const EMBEDDED_STEM_MIN_LEN: usize = 4;
const EMBEDDED_SYMBOL_BOOST_SCALE: f64 = 0.5;

const DEFINITION_KEYWORDS: &[&str] = &[
    "class",
    "module",
    "defmodule",
    "def",
    "interface",
    "struct",
    "enum",
    "trait",
    "type",
    "func",
    "function",
    "object",
    "abstract class",
    "data class",
    "fn",
    "fun",
    "package",
    "namespace",
    "protocol",
    "record",
    "typedef",
];

const SQL_DEFINITION_KEYWORDS: &[&str] = &[
    "CREATE TABLE",
    "CREATE VIEW",
    "CREATE PROCEDURE",
    "CREATE FUNCTION",
];

static DEFINITION_KEYWORD_BODY: Lazy<String> = Lazy::new(|| {
    DEFINITION_KEYWORDS
        .iter()
        .map(|kw| regex::escape(kw))
        .collect::<Vec<_>>()
        .join("|")
});

static SQL_KEYWORD_BODY: Lazy<String> = Lazy::new(|| {
    SQL_DEFINITION_KEYWORDS
        .iter()
        .map(|kw| regex::escape(kw))
        .collect::<Vec<_>>()
        .join("|")
});

const DEFINITION_BOOST_MULTIPLIER: f64 = 3.0;
const STEM_BOOST_MULTIPLIER: f64 = 1.0;
const FILE_COHERENCE_BOOST_FRAC: f64 = 0.2;
const AGGREGATE_TOP_N: usize = 3;
const AGGREGATE_DECAY: f64 = 0.2;

static STOPWORDS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    "a an and are as at be by do does for from has have how if in is it not of on or the to was \
     what when where which who why with"
        .split_whitespace()
        .collect()
});

pub fn is_symbol_query(query: &str) -> bool {
    SYMBOL_QUERY_RE.is_match(query.trim())
}

/// CamelCase/camelCase identifiers embedded in a natural-language query.
pub fn embedded_symbol_names(query: &str) -> Vec<String> {
    EMBEDDED_SYMBOL_RE
        .find_iter(query)
        .map(|m| m.as_str().to_string())
        .collect()
}

pub fn apply_query_boost(scores: &mut HashMap<usize, f64>, query: &str, chunks: &[Chunk]) {
    if scores.is_empty() {
        return;
    }
    let max_score = scores.values().cloned().fold(f64::NEG_INFINITY, f64::max);

    if is_symbol_query(query) {
        boost_symbol_definitions(scores, query, max_score, chunks);
    } else {
        boost_stem_matches(scores, query, max_score, chunks);
        boost_embedded_symbols(scores, query, max_score, chunks);
    }
}

pub fn boost_multi_chunk_files(scores: &mut HashMap<usize, f64>, chunks: &[Chunk]) {
    if scores.is_empty() {
        return;
    }
    let max_score = scores.values().cloned().fold(f64::NEG_INFINITY, f64::max);
    if max_score == 0.0 {
        return;
    }

    let mut file_sum: HashMap<&str, f64> = HashMap::new();
    let mut best_chunk: HashMap<&str, usize> = HashMap::new();

    for (&idx, &score) in scores.iter() {
        let fp = chunks[idx].file_path.as_str();
        *file_sum.entry(fp).or_default() += score;
        let is_best = best_chunk.get(fp).is_none_or(|&prev| score > scores[&prev]);
        if is_best {
            best_chunk.insert(fp, idx);
        }
    }

    let max_file_sum = file_sum.values().cloned().fold(f64::NEG_INFINITY, f64::max);
    let boost_unit = max_score * FILE_COHERENCE_BOOST_FRAC;

    for (fp, &idx) in &best_chunk {
        if let Some(&fsum) = file_sum.get(fp) {
            *scores.entry(idx).or_default() += boost_unit * fsum / max_file_sum;
        }
    }
}

/// Collapse chunk evidence into one representative score per file.
///
/// A file with several independently relevant chunks is stronger evidence than
/// a file with one accidental match, but summing every chunk would let large
/// files dominate. Keep the best three chunks with sharply diminishing returns
/// and retain the highest-scoring chunk as the location shown to the caller.
pub fn aggregate_file_scores(
    scores: &HashMap<usize, f64>,
    chunks: &[Chunk],
) -> HashMap<usize, f64> {
    if scores.is_empty() {
        return HashMap::new();
    }

    let mut by_file: HashMap<&str, Vec<(usize, f64)>> = HashMap::new();
    for (&idx, &score) in scores {
        by_file
            .entry(chunks[idx].file_path.as_str())
            .or_default()
            .push((idx, score));
    }

    let mut aggregated = HashMap::with_capacity(by_file.len());
    for candidates in by_file.values_mut() {
        candidates.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| chunks[a.0].start_line.cmp(&chunks[b.0].start_line))
        });
        let total = candidates
            .iter()
            .take(AGGREGATE_TOP_N)
            .enumerate()
            .map(|(rank, &(_, score))| score * AGGREGATE_DECAY.powi(rank as i32))
            .sum();
        aggregated.insert(candidates[0].0, total);
    }
    aggregated
}

fn extract_symbol_name(query: &str) -> &str {
    let q = query.trim();
    for sep in &["::", "\\", "->", "."] {
        if let Some(pos) = q.rfind(sep) {
            return &q[pos + sep.len()..];
        }
    }
    q
}

fn chunk_defines_symbol(chunk: &Chunk, symbol_name: &str) -> bool {
    chunk_defines_symbol_mode(chunk, symbol_name, true)
}

/// `syntax_tree` selects the declaration-set read: bare symbol lookups want
/// every defining site (fast set membership, complete receiver methods);
/// natural-language queries keep the keyword regex, whose top-level-only
/// bias is the better prior for "which of these same-named definitions is
/// the one the issue means" - measured on dev702 as +11/-6 top-1 otherwise.
fn chunk_defines_symbol_mode(chunk: &Chunk, symbol_name: &str, syntax_tree: bool) -> bool {
    if syntax_tree {
        if let Some(language) = chunk.language.as_deref() {
            if !crate::chunking::definition_node_kinds(language).is_empty() {
                return chunk.symbols.iter().any(|s| s == symbol_name);
            }
        }
    }
    let escaped = regex::escape(symbol_name);
    let ns_prefix = r"(?:[A-Za-z_][A-Za-z0-9_]*(?:\.|::))*";
    let tail = format!(r"\s+{ns_prefix}{escaped}(?:\s|[<({{\[;:]|$)");

    let general = format!(r"(?m)(?:^|\s)(?:{}){tail}", &*DEFINITION_KEYWORD_BODY);
    let sql = format!(r"(?mi)(?:^|\s)(?:{}){tail}", &*SQL_KEYWORD_BODY);

    Regex::new(&general).is_ok_and(|re| re.is_match(&chunk.content))
        || Regex::new(&sql).is_ok_and(|re| re.is_match(&chunk.content))
}

fn chunk_mentions_symbol(chunk: &Chunk, symbol_name: &str) -> bool {
    let escaped = regex::escape(symbol_name);
    let pattern = format!(r"(?m)(?:^|[^A-Za-z0-9_]){escaped}(?:$|[^A-Za-z0-9_])");
    Regex::new(&pattern).is_ok_and(|re| re.is_match(&chunk.content))
}

fn stem_matches(stem: &str, name: &str) -> bool {
    let stem_norm = stem.replace('_', "");
    stem == name
        || stem_norm == name
        || stem.trim_end_matches('s') == name
        || stem_norm.trim_end_matches('s') == name
}

fn definition_tier(
    chunk: &Chunk,
    names: &HashSet<String>,
    boost_unit: f64,
    syntax_tree: bool,
) -> Option<f64> {
    if !names
        .iter()
        .any(|name| chunk_defines_symbol_mode(chunk, name, syntax_tree))
    {
        return None;
    }
    let stem = Path::new(&chunk.file_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    let multiplier = if names
        .iter()
        .any(|name| stem_matches(&stem, &name.to_lowercase()))
    {
        1.5
    } else {
        1.0
    };
    Some(boost_unit * multiplier)
}

fn boost_symbol_definitions(
    scores: &mut HashMap<usize, f64>,
    query: &str,
    max_score: f64,
    chunks: &[Chunk],
) {
    let symbol_name = extract_symbol_name(query);
    let mut names = HashSet::new();
    names.insert(symbol_name.to_string());
    if symbol_name != query.trim() {
        names.insert(query.trim().to_string());
    }

    let boost_unit = max_score * DEFINITION_BOOST_MULTIPLIER;

    let existing: Vec<usize> = scores.keys().cloned().collect();
    for idx in existing {
        if let Some(tier) = definition_tier(&chunks[idx], &names, boost_unit, true) {
            *scores.entry(idx).or_default() += tier;
        }
    }

    // Definitions and public re-exports can live in generic entrypoints such
    // as `mod.rs` or `index.ts`, whose filename cannot identify the symbol.
    // Existing candidates still need the re-export boost; otherwise merely
    // reaching the candidate pool suppresses the public entrypoint signal.
    for (idx, chunk) in chunks.iter().enumerate() {
        if !is_entry_point(&chunk.file_path) {
            continue;
        }
        if !chunk_defines_symbol(chunk, symbol_name) {
            if chunk_mentions_symbol(chunk, symbol_name) {
                *scores.entry(idx).or_default() += boost_unit * 0.5;
            }
            continue;
        }
        if scores.contains_key(&idx) {
            continue;
        }
        let stem = Path::new(&chunk.file_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_lowercase();
        let multiplier = if stem_matches(&stem, &symbol_name.to_lowercase()) {
            1.5
        } else {
            1.0
        };
        scores.insert(idx, boost_unit * multiplier);
    }
}

fn boost_embedded_symbols(
    scores: &mut HashMap<usize, f64>,
    query: &str,
    max_score: f64,
    chunks: &[Chunk],
) {
    let names: HashSet<String> = EMBEDDED_SYMBOL_RE
        .find_iter(query)
        .map(|m| m.as_str().to_string())
        .collect();
    if names.is_empty() {
        return;
    }

    let boost_unit = max_score * DEFINITION_BOOST_MULTIPLIER * EMBEDDED_SYMBOL_BOOST_SCALE;

    let existing: Vec<usize> = scores.keys().cloned().collect();
    for idx in existing {
        if let Some(tier) = definition_tier(&chunks[idx], &names, boost_unit, false) {
            *scores.entry(idx).or_default() += tier;
        }
    }

    let symbols_lower: HashSet<String> = names.iter().map(|s| s.to_lowercase()).collect();
    for (idx, chunk) in chunks.iter().enumerate() {
        if scores.contains_key(&idx) {
            continue;
        }
        let stem = Path::new(&chunk.file_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_lowercase();
        let stem_norm = stem.replace('_', "");
        let matched = symbols_lower.iter().any(|sym| {
            stem == *sym
                || stem_norm == *sym
                || (stem.len() >= EMBEDDED_STEM_MIN_LEN && sym.starts_with(&stem))
                || (stem_norm.len() >= EMBEDDED_STEM_MIN_LEN && sym.starts_with(&stem_norm))
        });
        if !matched {
            continue;
        }
        if let Some(tier) = definition_tier(chunk, &names, boost_unit, false) {
            scores.insert(idx, tier);
        }
    }

    // Public entrypoints frequently re-export a symbol defined in another
    // package (for example `extract/mod.rs` or `response/mod.rs`). They are
    // useful navigation targets even when the chunk already has retrieval
    // evidence, so add to existing scores instead of skipping them.
    for (idx, chunk) in chunks.iter().enumerate() {
        if !is_entry_point(&chunk.file_path)
            || !names.iter().any(|name| chunk_mentions_symbol(chunk, name))
            || names.iter().any(|name| chunk_defines_symbol(chunk, name))
        {
            continue;
        }
        *scores.entry(idx).or_default() += boost_unit * 0.8;
    }
}

fn count_keyword_matches(keywords: &HashSet<String>, parts: &HashSet<String>) -> usize {
    let exact: HashSet<&String> = keywords.intersection(parts).collect();
    if exact.len() == keywords.len() {
        return exact.len();
    }
    let mut n = exact.len();
    for kw in keywords {
        if exact.contains(kw) {
            continue;
        }
        for part in parts {
            let (shorter, longer) = if kw.len() <= part.len() {
                (kw.as_str(), part.as_str())
            } else {
                (part.as_str(), kw.as_str())
            };
            if shorter.len() >= 3 && longer.starts_with(shorter) {
                n += 1;
                break;
            }
        }
    }
    n
}

fn boost_stem_matches(
    scores: &mut HashMap<usize, f64>,
    query: &str,
    max_score: f64,
    chunks: &[Chunk],
) {
    static WORD_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"[a-zA-Z_][a-zA-Z0-9_]*").unwrap());

    let keywords: HashSet<String> = WORD_RE
        .find_iter(query)
        .map(|m| m.as_str().to_lowercase())
        .filter(|w| w.len() > 2 && !STOPWORDS.contains(w.as_str()))
        .collect();
    if keywords.is_empty() {
        return;
    }

    let boost = max_score * STEM_BOOST_MULTIPLIER;
    let mut path_cache: HashMap<String, HashSet<String>> = HashMap::new();

    // Path agreement reranks files that already have retrieval evidence. Pure
    // path-only candidates are handled by the file-level path scorer; injecting
    // every matching chunk here lets generic names overwhelm content evidence.
    let existing: Vec<usize> = scores.keys().copied().collect();
    for idx in existing {
        let chunk = &chunks[idx];
        let parts = path_cache
            .entry(chunk.file_path.clone())
            .or_insert_with(|| {
                let path = Path::new(&chunk.file_path);
                let mut parts: HashSet<String> =
                    split_identifier(path.file_stem().and_then(|s| s.to_str()).unwrap_or(""))
                        .into_iter()
                        .collect();
                if let Some(parent_name) = path
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                {
                    if parent_name != "." && parent_name != "/" && parent_name != ".." {
                        parts.extend(split_identifier(parent_name));
                    }
                }
                parts
            });

        let n = count_keyword_matches(&keywords, parts);
        if n > 0 {
            let match_ratio = n as f64 / keywords.len() as f64;
            if match_ratio >= 0.10 {
                let path_boost = boost * match_ratio;
                *scores.entry(idx).or_default() += path_boost;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(file_path: &str, start_line: usize) -> Chunk {
        Chunk::new(
            "fn example() {}".to_string(),
            file_path.to_string(),
            start_line,
            start_line + 1,
            Some("rust".to_string()),
        )
    }

    #[test]
    fn aggregate_file_scores_keeps_diminishing_top_chunks() {
        let chunks = vec![
            chunk("src/a.rs", 1),
            chunk("src/a.rs", 20),
            chunk("src/a.rs", 40),
            chunk("src/a.rs", 60),
            chunk("src/b.rs", 1),
        ];
        let scores = HashMap::from([(0, 1.0), (1, 0.8), (2, 0.6), (3, 0.5), (4, 0.9)]);

        let aggregated = aggregate_file_scores(&scores, &chunks);

        assert_eq!(aggregated.len(), 2);
        assert_eq!(
            aggregated.get(&0).copied(),
            Some(1.0 + 0.8 * AGGREGATE_DECAY + 0.6 * AGGREGATE_DECAY.powi(2))
        );
        assert_eq!(aggregated.get(&4).copied(), Some(0.9));
    }

    #[test]
    fn symbol_definition_scan_finds_generic_entrypoint_files() {
        let chunks = vec![
            Chunk::new(
                "pub trait FromRequest {}".into(),
                "src/extract/mod.rs".into(),
                1,
                1,
                Some("rust".into()),
            ),
            chunk("src/other.rs", 1),
        ];
        let mut scores = HashMap::from([(1, 0.1)]);
        apply_query_boost(&mut scores, "FromRequest", &chunks);
        assert!(scores.contains_key(&0));
    }

    #[test]
    fn symbol_definition_scan_does_not_inject_arbitrary_files() {
        let chunks = vec![
            Chunk::new(
                "export class ZodType {}".into(),
                "src/v3/types.ts".into(),
                1,
                1,
                Some("typescript".into()),
            ),
            chunk("src/current.rs", 1),
        ];
        let mut scores = HashMap::from([(1, 0.1)]);
        apply_query_boost(&mut scores, "ZodType", &chunks);
        assert!(!scores.contains_key(&0));
    }

    #[test]
    fn embedded_symbol_scan_finds_entrypoint_reexports() {
        let chunks = vec![
            Chunk::new(
                "pub use core::response::{IntoResponse, Response};".into(),
                "src/response/mod.rs".into(),
                1,
                1,
                Some("rust".into()),
            ),
            chunk("src/other.rs", 1),
        ];
        let mut scores = HashMap::from([(1, 0.1)]);
        apply_query_boost(
            &mut scores,
            "how IntoResponse converts handler return values",
            &chunks,
        );
        assert!(scores.contains_key(&0));
    }

    #[test]
    fn embedded_symbol_scan_boosts_existing_entrypoint_reexports() {
        let chunks = vec![
            Chunk::new(
                "pub use core::response::{IntoResponse, Response};".into(),
                "src/response/mod.rs".into(),
                1,
                1,
                Some("rust".into()),
            ),
            chunk("src/other.rs", 1),
        ];
        let mut scores = HashMap::from([(0, 0.05), (1, 0.1)]);
        let before = scores[&0];
        apply_query_boost(
            &mut scores,
            "how IntoResponse converts handler return values",
            &chunks,
        );
        assert!(scores[&0] > before);
    }

    #[test]
    fn symbol_scan_boosts_public_entrypoint_reexports() {
        let chunks = vec![
            Chunk::new(
                "pub use axum_core::extract::FromRequest;".into(),
                "src/extract/mod.rs".into(),
                1,
                1,
                Some("rust".into()),
            ),
            chunk("src/other.rs", 1),
        ];
        let mut scores = HashMap::from([(0, 0.05), (1, 0.1)]);
        let before = scores[&0];
        apply_query_boost(&mut scores, "FromRequest", &chunks);
        assert!(scores[&0] > before);
    }
}
