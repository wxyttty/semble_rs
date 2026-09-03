use std::collections::HashMap;

use ndarray::Array1;
use rayon::prelude::*;

use crate::bm25::Bm25Index;
use crate::encoder::{SemanticIndex, StaticEncoder};
use crate::graph::DependencyGraph;
use crate::ranking::boosting::{embedded_symbol_names, is_symbol_query};
use crate::ranking::{
    action_filename_path_scores, aggregate_file_scores, api_intent_path_score, apply_query_boost,
    default_transform_path_score, file_path_scores_with_stats, file_version_scores_with_stats,
    filename_path_scores, focused_intent_path_score, identifier_path_score,
    issue_file_path_scores_for_paths, agent_contract_path_score, demo_tree_penalty,
    language_path_score, module_overview_path_score, rerank_topk, resolve_alpha, PathStats,
    version_variant_path_score,
};
use crate::tokens::{
    contains_cjk, extract_anchor_terms, extract_focused_query,
    is_architecture_query, semantic_query, split_identifier, tokenize_query,
};
pub use crate::types::{Chunk, MatchLine, SearchResult};

const MIN_SCORE_RATIO: f64 = 0.12;
const PATH_SCORE_WEIGHT: f64 = 0.45;
const ARCHITECTURE_PATH_SCORE_WEIGHT: f64 = 0.6;
const API_INTENT_PATH_WEIGHT: f64 = 1.0;
const IDENTIFIER_PATH_WEIGHT: f64 = 0.65;
const LANGUAGE_PATH_WEIGHT: f64 = 0.55;
const FILENAME_PATH_WEIGHT: f64 = 0.9;
const ACTION_FILENAME_PATH_WEIGHT: f64 = 0.8;
const MODULE_OVERVIEW_PATH_WEIGHT: f64 = 1.0;
const DEFAULT_TRANSFORM_PATH_WEIGHT: f64 = 0.85;
const FOCUSED_INTENT_PATH_WEIGHT: f64 = 1.05;
const VERSION_PATH_WEIGHT: f64 = 0.25;
const VERSION_VARIANT_PATH_WEIGHT: f64 = 0.75;
// Multi-view candidate union: focused-view scores are union-maxed into the
// full-issue scores below this cap so the full view always wins ties and the
// focused view can only promote candidates, never replace the main ranking.
const FOCUSED_VIEW_WEIGHT: f64 = 0.9;
// Novel focused-only candidates join the pool for recall but must not carry
// enough score to displace full-view rankings by themselves; per-view min-max
// normalization otherwise forces the focused view's best match to the cap
// even when its absolute similarity is poor.
const FOCUSED_NOVEL_BASE: f64 = 0.3;

// Exact path mentions in an issue are near-direct evidence; stronger than
// the fuzzy word-level FILENAME_PATH_WEIGHT family.
const ISSUE_PATH_WEIGHT: f64 = 1.2;
// The query names an identifier this chunk declares - the strongest single
// signal for "where is X defined" questions.
fn path_score_weight(query: &str) -> f64 {
    let lower = query.to_ascii_lowercase();
    let diagnostic = [
        "failed",
        "failure",
        "error",
        "not found",
        "unknown",
        "must not",
        "cannot",
        "can't",
    ];
    if diagnostic.iter().any(|term| lower.contains(term)) {
        0.0
    } else if !contains_cjk(query) && is_architecture_query(query) {
        ARCHITECTURE_PATH_SCORE_WEIGHT
    } else {
        PATH_SCORE_WEIGHT
    }
}

/// Additive ceiling for a multi-query variant's influence on the primary
/// z-scored map (z-scores span roughly +/-1 around the mean).
const MULTIQUERY_BONUS: f64 = 0.35;

/// Natural-language stop words stripped for multi-query variants.
const MULTIQUERY_STOP: &[&str] = &[
    "how", "to", "the", "a", "an", "in", "for", "of", "with", "using",
    "use", "do", "i", "my", "is", "are", "on", "at", "where", "what",
];

/// Keyword-ish reformulations of the original query. PoC-measured +2.7pt
/// NDCG@10 on sampled CosQA via 3-way RRF (original + both variants).
fn query_variants(query: &str) -> Vec<String> {
    let stripped: Vec<&str> = query
        .split_whitespace()
        .filter(|w| !MULTIQUERY_STOP.contains(&w.to_ascii_lowercase().as_str()))
        .collect();
    let mut out = Vec::new();
    if !stripped.is_empty() {
        out.push(stripped.join(" "));
        if stripped.len() > 3 {
            out.push(stripped[stripped.len() - 3..].join(" "));
        }
    }
    if let Some(alias) = cjk_filename_alias(query) {
        out.push(alias);
    }
    out.retain(|v| v != query);
    out
}

/// Offline stand-in for OCE's LLM filename-variant rewriting. CJK queries
/// share no surface tokens with English file names ("变更历史在哪里" vs
/// CHANGELOG.md), and CJK already avoids the semantic channel, so without
/// an alias bridge the BM25 path can never reach the target file. Entries
/// are generic world knowledge (concept → common file-name stems), not
/// single-repo priors — same generalization contract as OCE's
/// EXTENSION_SEMANTICS table.
const CJK_FILENAME_ALIASES: &[(&[&str], &str, &[&str])] = &[
    (
        &["变更", "修改", "历史", "版本", "更新", "변경", "버전", "이력"],
        "CHANGELOG CHANGES HISTORY",
        &["md", "rst", "txt"],
    ),
    (
        &["许可", "授权", "版权", "라이선스", "저작권"],
        "LICENSE COPYING NOTICE",
        &[],
    ),
    (
        &["贡献", "기여"],
        "CONTRIBUTING CONTRIBUTORS",
        &[],
    ),
    (
        &["配置", "설정"],
        "config settings setup",
        &["yaml", "yml", "toml", "ini", "json"],
    ),
    (
        &["构建", "编译", "빌드", "컴파일"],
        "build Makefile compile",
        &[],
    ),
    (
        &["测试", "테스트"],
        "test tests spec",
        &[],
    ),
    (
        &["安装", "설치"],
        "install INSTALL setup",
        &[],
    ),
    (
        &["架构", "아키텍처"],
        "ARCHITECTURE design overview",
        &["md", "rst", "txt"],
    ),
];

/// When a CJK/Hangul query hits a concept in `CJK_FILENAME_ALIASES`, return
/// the alias file-name stems as one extra query variant. Only fires for
/// CJK queries — English queries already share the token space.
fn cjk_filename_alias(query: &str) -> Option<String> {
    cjk_filename_alias_stems(query).map(|s| s.to_string())
}

/// Shared stem lookup for the query-variant and artifact-injection paths.
fn cjk_filename_alias_stems(query: &str) -> Option<&'static str> {
    cjk_filename_alias_entry(query).map(|(_, stems, _)| stems)
}

/// Extension mapping for the artifact-injection second pass: a CJK concept
/// that names a document/config artifact activates the same restricted
/// extension pass that English artifact queries get from their intent regex.
pub fn cjk_filename_alias_exts(query: &str) -> Option<&'static [&'static str]> {
    cjk_filename_alias_entry(query).and_then(|(_, _, exts)| (!exts.is_empty()).then_some(exts))
}

fn cjk_filename_alias_entry(
    query: &str,
) -> Option<(
    &'static [&'static str],
    &'static str,
    &'static [&'static str],
)> {
    if !crate::tokens::contains_cjk_or_hangul(query) {
        return None;
    }
    CJK_FILENAME_ALIASES
        .iter()
        .find(|(markers, _, _)| markers.iter().any(|m| query.contains(m)))
        .map(|(m, s, e)| (*m, *s, *e))
}

/// Damping constant for reciprocal-rank fusion: large enough that one extra
/// vote cannot vault a candidate over a rank gap, small enough that rank 1
/// still dominates rank 10. Shared by the channel fusion below and by
/// `fuse_groups`.
pub(crate) const RRF_K: f64 = 60.0;

/// Reciprocal-rank fusion of already-scored candidate maps (one per query
/// round). Each map contributes one vote per entry: 1/(60+rank+1).
fn rrf_merge(maps: &[HashMap<usize, f64>]) -> HashMap<usize, f64> {
    let mut fused: HashMap<usize, f64> = HashMap::new();
    for m in maps {
        let mut ranked: Vec<(usize, f64)> = m.iter().map(|(&i, &v)| (i, v)).collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for (rank, &(idx, _)) in ranked.iter().enumerate() {
            *fused.entry(idx).or_insert(0.0) += 1.0 / (RRF_K + rank as f64 + 1.0);
        }
    }
    fused
}

/// Injected artifact candidates enter at this fraction of the current best
/// score: high enough to reach top-5, low enough to stay behind a strongly
/// matching code file when the intent term was a false positive.
const ARTIFACT_INTENT_INJECT_FLOOR: f64 = 0.6;


fn normalize_scores(scores: &HashMap<usize, f64>) -> HashMap<usize, f64> {
    // Default is z-standardization: min-max lets a single outlier compress
    // the whole mid-pack into a narrow band, while z-scores preserve relative
    // spacing under skewed channel distributions. Measured on held-out evals:
    // jcfx-zh +2.6pt / jcfx-en +1.4pt / CosQA +0.6pt, oc-en -0.3pt (noise).
    // SEMBLE_NORM=minmax restores the legacy interpolation input.
    if std::env::var("SEMBLE_NORM").ok().as_deref() == Some("minmax") {
        return min_max_normalize(scores);
    }
    if scores.is_empty() {
        return HashMap::new();
    }
    let n = scores.len() as f64;
    // Sum in a deterministic order (by chunk index): HashMap iteration order
    // differs per process, and fp reassociation noise would otherwise decide
    // the order of exactly-tied candidates (identical-content chunks).
    let mut ordered: Vec<(&usize, &f64)> = scores.iter().collect();
    ordered.sort_by_key(|(idx, _)| **idx);
    let mean = ordered.iter().map(|(_, &v)| v).sum::<f64>() / n;
    let var = ordered.iter().map(|(_, &v)| (v - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt().max(1e-9);
    scores
        .iter()
        .map(|(&idx, &v)| (idx, (v - mean) / std))
        .collect()
}

fn min_max_normalize(scores: &HashMap<usize, f64>) -> HashMap<usize, f64> {
    if scores.is_empty() {
        return HashMap::new();
    }
    let low = scores.values().copied().fold(f64::INFINITY, f64::min);
    let high = scores.values().copied().fold(f64::NEG_INFINITY, f64::max);
    if high <= low {
        return scores.keys().map(|&idx| (idx, 1.0)).collect();
    }
    let span = high - low;
    scores
        .iter()
        .map(|(&idx, &score)| (idx, (score - low) / span))
        .collect()
}

fn selector_to_mask(selector: Option<&[usize]>, size: usize) -> Option<Vec<bool>> {
    let indices = selector?;
    let mut mask = vec![false; size];
    for &idx in indices {
        if idx < size {
            mask[idx] = true;
        }
    }
    Some(mask)
}

/// Restricted Damerau-Levenshtein (OSA) with early abandon: adjacent
/// transpositions count as one edit, which is the dominant typo class
/// ("tow"/"two", "retrun"/"return") that plain Levenshtein scores as 2.
/// Returns Some(d) only when the distance is within `maxd`.
fn edit_distance_bounded(a: &[u8], b: &[u8], maxd: usize) -> Option<usize> {
    let (a, b) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let n = b.len();
    if a.len() + maxd < n {
        return None;
    }
    // Recycled rolling buffer; only read from iteration i=1 onward (guarded
    // by `i > 0`), by which point the swaps below have filled it with row 0.
    let mut prev2: Vec<usize> = vec![0usize; n + 1];
    let mut prev: Vec<usize> = (0..=n).collect(); // row i-1
    let mut cur = vec![0usize; n + 1];
    for (i, &ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        let mut row_min = cur[0];
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            let mut v = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
            if i > 0 && j > 0 && ca == b[j - 1] && a[i - 1] == cb {
                v = v.min(prev2[j - 1] + 1);
            }
            cur[j + 1] = v;
            row_min = row_min.min(v);
        }
        if row_min > maxd {
            return None;
        }
        std::mem::swap(&mut prev2, &mut prev);
        std::mem::swap(&mut prev, &mut cur);
    }
    let d = prev[n];
    (d <= maxd).then_some(d)
}

/// Vocab-level spelling correction for natural-language queries. StackOverflow
/// style queries carry typos ("captolize", "datafrmae") that are absent from
/// the BM25 vocabulary and decompose into noise subwords for the encoder.
/// An out-of-vocab token contributes nothing to BM25, so replacing it can
/// only add lexical evidence; the embedding also sees the corrected text.
///
/// OPT-IN (SEMBLE_SPELL=on): on reg121 the corrections fired on legitimate
/// low-frequency words ("uploaded", "certificate") and churned 6 tasks down
/// / 3 up, dropping hit1 0.9008→0.8926 - the gate loss outweighs the small
/// dev500 gain (+0.2pt). Gated off for symbol queries (an OOV identifier
/// must stay untouched) and CJK/Hangul queries (distance-based correction
/// is meaningless there).
pub(crate) fn correct_spelling(query: &str, bm25_index: &crate::bm25::Bm25Index) -> String {
    if std::env::var("SEMBLE_SPELL").ok().as_deref() != Some("on") {
        return query.to_string();
    }
    if is_symbol_query(query) || crate::tokens::contains_cjk_or_hangul(query) {
        return query.to_string();
    }
    let mut corrected: Vec<(String, Option<String>)> = Vec::new();
    let mut changed = false;
    for word in query.split_whitespace() {
        let lw = word.to_lowercase();
        let fix = if lw.len() >= 5
            && lw.bytes().all(|b| b.is_ascii_alphabetic())
            && bm25_index.idf_of(&lw).is_none()
        {
            let maxd = if lw.len() >= 8 { 2 } else { 1 };
            let a = lw.as_bytes();
            let mut best: Option<(usize, usize, &str)> = None;
            for term in bm25_index.vocab() {
                if term.len() < 3
                    || term.len().abs_diff(lw.len()) > maxd
                    || term == lw
                {
                    continue;
                }
                if let Some(d) = edit_distance_bounded(a, term.as_bytes(), maxd) {
                    let df = bm25_index.df_of(term).unwrap_or(0);
                    if df < 2 {
                        continue;
                    }
                    // Lexicographic vocab order makes the first of equal
                    // (distance, df) candidates the deterministic winner.
                    if best.is_none_or(|(bd, bdf, _)| d < bd || (d == bd && df > bdf)) {
                        best = Some((d, df, term));
                    }
                }
            }
            best.map(|(_, _, term)| term.to_string())
        } else {
            None
        };
        if fix.is_some() {
            changed = true;
        }
        corrected.push((word.to_string(), fix));
    }
    if !changed {
        return query.to_string();
    }
    corrected
        .into_iter()
        .map(|(word, fix)| fix.unwrap_or(word))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod spell_tests {
    use super::*;

    fn fixture() -> crate::bm25::Bm25Index {
        // Correction is opt-in (SEMBLE_SPELL=on); spell tests all write the
        // same value so the env race between parallel tests is benign.
        std::env::set_var("SEMBLE_SPELL", "on");
        let docs: Vec<Vec<String>> = vec![
            vec!["capitalize".into(), "string".into(), "python".into()],
            vec!["capitalize".into(), "letter".into()],
            vec!["dataframe".into(), "columns".into(), "duplicate".into()],
            vec!["dataframe".into(), "check".into()],
        ];
        crate::bm25::Bm25Index::new(&docs)
    }

    #[test]
    fn edit_distance_bounded_matches_osa() {
        assert_eq!(edit_distance_bounded(b"format", b"formate", 1), Some(1));
        // Adjacent transposition counts as one edit (OSA, not Levenshtein).
        assert_eq!(edit_distance_bounded(b"tow", b"two", 1), Some(1));
        assert_eq!(edit_distance_bounded(b"retrun", b"return", 1), Some(1));
        assert_eq!(edit_distance_bounded(b"abc", b"xyz", 1), None);
        assert_eq!(edit_distance_bounded(b"kitten", b"sitting", 2), None);
        assert_eq!(edit_distance_bounded(b"kitten", b"sitten", 1), Some(1));
    }

    #[test]
    fn corrects_oov_token_to_vocab_neighbor() {
        let idx = fixture();
        // OOV with a clear distance-1 vocab neighbor gets corrected.
        assert_eq!(correct_spelling("capitlize string", &idx), "capitalize string");
        assert_eq!(correct_spelling("datafrmae columns", &idx), "dataframe columns");
        // In-vocab tokens stay untouched.
        assert_eq!(correct_spelling("capitalize columns", &idx), "capitalize columns");
        // Short tokens (len < 5) are never rewritten.
        assert_eq!(correct_spelling("dups check", &idx), "dups check");
    }

    #[test]
    fn symbol_queries_bypass_correction() {
        let idx = fixture();
        assert_eq!(correct_spelling("my_symbol", &idx), "my_symbol");
        assert_eq!(
            correct_spelling("\u{68c0}\u{67e5} dataframe", &idx),
            "\u{68c0}\u{67e5} dataframe"
        );
    }

    #[test]
    fn deterministic_when_two_candidates_tie() {
        // Equally distant candidates resolve by document frequency, then by
        // lexicographic vocab order - repeated calls agree.
        let idx = fixture();
        let a = correct_spelling("datafram check", &idx);
        let b = correct_spelling("datafram check", &idx);
        assert_eq!(a, b);
    }
}

fn expand_query_tokens(tokens: &[String]) -> Vec<String> {    let mut expanded = tokens.to_vec();
    for token in tokens {
        let candidate = if let Some(stem) = token.strip_suffix("ing") {
            Some(format!("{stem}e"))
        } else if let Some(stem) = token.strip_suffix("ation") {
            Some(format!("{stem}ate"))
        } else if let Some(stem) = token.strip_suffix("tion") {
            Some(format!("{stem}te"))
        } else if let Some(stem) = token.strip_suffix("ies") {
            Some(format!("{stem}y"))
        } else if token.len() > 4 {
            token.strip_suffix('s').map(str::to_string)
        } else {
            None
        };
        if let Some(candidate) = candidate {
            if candidate.len() >= 3 && !expanded.contains(&candidate) {
                expanded.push(candidate);
            }
        }
    }
    expanded
}

fn find_match_lines(chunk: &Chunk, query: &str) -> Vec<MatchLine> {
    let query_lower = query.to_lowercase();
    let keywords: Vec<&str> = query_lower
        .split_whitespace()
        .filter(|w| w.len() >= 2)
        .collect();
    if keywords.is_empty() {
        return Vec::new();
    }

    let mut matches = Vec::new();
    for (i, line) in chunk.content.lines().enumerate() {
        let line_lower = line.to_lowercase();
        if keywords.iter().any(|kw| line_lower.contains(kw)) {
            matches.push(MatchLine {
                line: chunk.start_line + i,
                content: line.trim().to_string(),
            });
        }
    }
    matches
}

/// ASCII case-insensitive substring search over raw bytes, no allocation.
/// Valid where `to_lowercase().contains()` semantics are required only for
/// ASCII needles on ASCII content; callers must route non-ASCII content
/// through a real lowercase (Unicode chars like İ/ſ/K lowercase to ASCII and
/// would be missed here).
fn ascii_ci_contains(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if haystack.len() < needle.len() {
        return false;
    }
    let first = needle[0];
    let (lo, hi) = (first.to_ascii_lowercase(), first.to_ascii_uppercase());
    let mut start = 0;
    while start + needle.len() <= haystack.len() {
        let window = &haystack[start..];
        let pos = if lo == hi {
            memchr::memchr(lo, window)
        } else {
            memchr::memchr2(lo, hi, window)
        };
        let Some(pos) = pos else { return false };
        if pos + needle.len() > window.len() {
            return false;
        }
        // Cheap second-byte rejection before the full compare: most first-byte
        // hits are false positives on common letters.
        if needle.len() > 2 {
            let second = window[pos + 1];
            if second.to_ascii_lowercase() != needle[1].to_ascii_lowercase() {
                start += pos + 1;
                continue;
            }
        }
        if window[pos..pos + needle.len()].eq_ignore_ascii_case(needle) {
            return true;
        }
        start += pos + 1;
    }
    false
}

fn boost_sibling_chunks(scores: &mut HashMap<usize, f64>, chunks: &[Chunk], query: &str) {
    let keywords: Vec<String> = query
        .to_lowercase()
        .split_whitespace()
        .filter(|w| w.len() >= 3)
        .map(String::from)
        .collect();
    if keywords.is_empty() {
        return;
    }

    // Single pass over the corpus without allocating a lowercase copy of
    // every chunk: ASCII keywords match ASCII-ci against raw bytes; chunks
    // containing any non-ASCII byte fall back to a per-chunk to_lowercase
    // (rare in code) so Unicode case folding keeps its exact semantics.
    // Non-ASCII keywords can never match ASCII content under to_lowercase
    // semantics, so those comparisons are skipped outright.
    // The scan is embarrassingly parallel; per-chunk match counts are
    // independent, batches are merged in chunk-index order, and the merged
    // values are identical to a sequential scan.
    let use_rayon = chunks.len() >= 4096;
    let matched: Vec<(usize, usize)> = if use_rayon {
        let batch = (chunks.len() / rayon::current_num_threads().max(1)).clamp(256, 4096);
        let batches: Vec<Vec<(usize, usize)>> = chunks
            .par_chunks(batch)
            .enumerate()
            .map(|(batch_idx, slice)| {
                slice
                    .iter()
                    .enumerate()
                    .filter_map(|(j, chunk)| {
                        let idx = batch_idx * batch + j;
                        let mc = sibling_match_count(chunk, &keywords);
                        (mc > 0).then_some((idx, mc))
                    })
                    .collect()
            })
            .collect();
        batches.into_iter().flatten().collect()
    } else {
        chunks
            .iter()
            .enumerate()
            .filter_map(|(idx, chunk)| {
                let mc = sibling_match_count(chunk, &keywords);
                (mc > 0).then_some((idx, mc))
            })
            .collect()
    };

    let mut file_has_match: HashMap<&str, f64> = HashMap::new();
    for (idx, mc) in &matched {
        let chunk = &chunks[*idx];
        let fp = chunk.file_path.as_str();
        let score = scores.get(idx).copied().unwrap_or(0.001);
        let entry = file_has_match.entry(fp).or_insert(0.0);
        if score > *entry {
            *entry = score;
        }
    }
    for (idx, mc) in matched {
        if let Some(existing) = scores.get_mut(&idx) {
            let boost = *existing * 0.3 * mc as f64;
            *existing += boost;
        } else if let Some(&file_score) = file_has_match.get(chunks[idx].file_path.as_str()) {
            scores.insert(idx, file_score * (0.8 + 0.2 * mc as f64));
        }
    }
}

/// Keyword containment count for one chunk (see `boost_sibling_chunks` for
/// the exactness contract of the ASCII and Unicode paths).
fn sibling_match_count(chunk: &Chunk, keywords: &[String]) -> usize {
    let ascii_content = chunk.content.is_ascii();
    // Per-chunk lowercase computed at most once (non-ASCII chunks only).
    let lowered;
    if ascii_content {
        keywords
            .iter()
            .filter(|kw| {
                kw.is_ascii() && ascii_ci_contains(chunk.content.as_bytes(), kw.as_bytes())
            })
            .count()
    } else {
        lowered = chunk.content.to_lowercase();
        keywords
            .iter()
            .filter(|kw| lowered.contains(kw.as_str()))
            .count()
    }
}

fn filter_low_scores(results: Vec<SearchResult>) -> Vec<SearchResult> {
    if results.len() <= 1 {
        return results;
    }
    let top_score = results[0].score;
    if top_score <= 0.0 {
        return Vec::new();
    }
    let min = top_score * MIN_SCORE_RATIO;
    results.into_iter().filter(|r| r.score >= min).collect()
}

fn boost_from_graph(
    scores: &mut HashMap<usize, f64>,
    chunks: &[Chunk],
    file_chunk_map: &HashMap<String, Vec<usize>>,
    graph: &DependencyGraph,
) {
    if scores.is_empty() {
        return;
    }
    let max_score = scores.values().cloned().fold(f64::NEG_INFINITY, f64::max);
    if max_score <= 0.0 {
        return;
    }

    let mut top_files: Vec<(&str, f64)> = Vec::new();
    for (&idx, &score) in scores.iter() {
        let fp = chunks[idx].file_path.as_str();
        if score >= max_score * 0.5 {
            top_files.push((fp, score));
        }
    }
    // Deterministic processing order: two top files competing to inject the
    // same dependent chunk used to be decided by HashMap iteration order.
    top_files.sort_unstable_by(|a, b| a.0.cmp(b.0));
    top_files.dedup_by(|a, b| a.0 == b.0);

    let boost = max_score * 0.3;
    for (top_fp, _) in &top_files {
        let dependents = graph.dependents(top_fp);
        if let Some(node) = graph.deps(top_fp) {
            for dep in &node.depends_on {
                // file_chunk_map (file -> chunk indices) replaces the former
                // O(all chunks) linear scan per dependency.
                for &idx in file_chunk_map.get(dep).map(Vec::as_slice).unwrap_or(&[]) {
                    if !scores.contains_key(&idx) {
                        scores.insert(idx, boost * 0.5);
                    }
                }
            }
        }
        for dep_fp in dependents {
            for &idx in file_chunk_map.get(dep_fp).map(Vec::as_slice).unwrap_or(&[]) {
                if !scores.contains_key(&idx) {
                    scores.insert(idx, boost * 0.3);
                }
            }
        }
    }
}

pub fn search_bm25(
    query: &str,
    bm25_index: &Bm25Index,
    chunks: &[Chunk],
    top_k: usize,
    selector: Option<&[usize]>,
) -> Vec<SearchResult> {
    let tokens = expand_query_tokens(&tokenize_query(query));
    if tokens.is_empty() {
        return Vec::new();
    }
    let mask = selector_to_mask(selector, chunks.len());
    let scores = bm25_index.get_scores(&tokens, mask.as_deref());

    let mut indexed: Vec<(usize, f64)> = scores
        .iter()
        .enumerate()
        .filter(|(_, &s)| s > 0.0)
        .map(|(i, &s)| (i, s as f64))
        .collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    indexed.truncate(top_k);

    let results: Vec<SearchResult> = indexed
        .into_iter()
        .map(|(idx, score)| {
            let match_lines = find_match_lines(&chunks[idx], query);
            SearchResult {
                chunk: chunks[idx].clone(),
                score,
                match_lines,
                channels: Some("fts".to_string()),
            }
        })
        .collect();

    filter_low_scores(results)
}

/// Greedily admit ranked results while they fit in `line_budget` total lines.
/// A result that no longer fits is skipped, never truncated, so a smaller
/// later result can still fill what it would have consumed. Rank order is
/// untouched: this filters, it never reorders. Ported from upstream semble's
/// `_fit_to_budget` for agent callers working under a token budget.
pub fn fit_results_to_line_budget(
    results: Vec<SearchResult>,
    line_budget: usize,
) -> Vec<SearchResult> {
    if line_budget == 0 {
        return results;
    }
    let mut kept = Vec::with_capacity(results.len());
    let mut remaining = line_budget;
    for result in results {
        let span = result.chunk.end_line.saturating_sub(result.chunk.start_line) + 1;
        if span <= remaining {
            remaining -= span;
            kept.push(result);
            if remaining == 0 {
                break;
            }
        }
    }
    kept
}

/// Reciprocal-rank fusion across query groups, for callers that ran `search`
/// once per question and want one merged list (`--fuse`).
///
/// Raw scores cannot be compared across queries - each group normalised
/// against its own candidate set - so votes come from rank, in the same
/// 1/(RRF_K+rank) shape the BM25/vector fusion uses. Duplicate chunks (same
/// file and line span) collapse and gain from each group that recalled them;
/// distinct chunks of one file stay separate, since asking several questions
/// is precisely how an agent reaches the second relevant span in a file.
/// Scores are re-normalised to (0, 1] so the printed number keeps its usual
/// meaning.
pub fn fuse_groups(groups: &[Vec<SearchResult>], top_k: usize) -> Vec<SearchResult> {
    use std::collections::HashMap;

    let mut fused: HashMap<String, (f64, SearchResult)> = HashMap::new();
    for group in groups {
        for (rank, result) in group.iter().enumerate() {
            let vote = 1.0 / (RRF_K + rank as f64 + 1.0);
            let entry = fused.entry(result.chunk.location()).or_insert_with(|| {
                (
                    0.0,
                    SearchResult {
                        channels: None,
                        ..result.clone()
                    },
                )
            });
            entry.0 += vote;
            // Whichever group ranked it highest describes the match best.
            if result.score > entry.1.score {
                entry.1.match_lines = result.match_lines.clone();
                entry.1.channels = result.channels.clone();
            }
        }
    }
    let mut merged: Vec<SearchResult> = fused
        .into_values()
        .map(|(score, mut result)| {
            result.score = score;
            result
        })
        .collect();
    // Deterministic tie-break (score desc, then location) so an exactly-tied
    // pair cannot reorder between runs.
    merged.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.chunk.location().cmp(&b.chunk.location()))
    });
    let (min, max) = merged
        .iter()
        .map(|r| r.score)
        .fold((f64::MAX, f64::MIN), |(mn, mx), s| (mn.min(s), mx.max(s)));
    if max > min {
        for r in &mut merged {
            r.score = (r.score - min) / (max - min);
        }
    } else if !merged.is_empty() {
        merged.iter_mut().for_each(|r| r.score = 1.0);
    }
    merged.truncate(top_k.max(1));
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cjk_alias_variant_generated_for_cjk_queries() {
        assert_eq!(
            cjk_filename_alias("版本变更历史在哪里").as_deref(),
            Some("CHANGELOG CHANGES HISTORY")
        );
        assert_eq!(
            cjk_filename_alias("라이선스 파일이 어디에 있나요").as_deref(),
            Some("LICENSE COPYING NOTICE")
        );
        assert_eq!(
            cjk_filename_alias("配置文件在哪里").as_deref(),
            Some("config settings setup")
        );
        // 无概念命中 → None
        assert_eq!(cjk_filename_alias("随机函数实现"), None);
        // 非CJK 查询永不触发
        assert_eq!(cjk_filename_alias("version change history"), None);
    }

    #[test]
    fn query_variants_includes_cjk_alias() {
        let variants = query_variants("版本变更历史在哪里");
        assert!(variants.iter().any(|v| v.contains("CHANGELOG")), "{variants:?}");
        // 英文查询无别名变体
        let en = query_variants("version change history");
        assert!(!en.iter().any(|v| v.contains("CHANGELOG")));
    }

    fn budget_chunk(start: usize, end: usize) -> SearchResult {
        SearchResult {
            chunk: Chunk::new("x".into(), format!("f{}.rs", start), start, end, None),
            score: 1.0,
            match_lines: vec![],
            channels: None,
        }
    }

    #[test]
    fn fuse_groups_promotes_chunks_recalled_by_several_groups() {
        // Each group normalised against its own candidate set, so the raw
        // scores here are meaningless across groups - only ranks count.
        let a = vec![budget_chunk(1, 5), budget_chunk(10, 15)];
        let b = vec![budget_chunk(10, 15), budget_chunk(20, 25)];
        let fused = fuse_groups(&[a, b], 10);
        assert_eq!(fused.len(), 3, "shared chunk must collapse, not duplicate");
        // f10 got a vote from both groups; f1 only from one.
        assert_eq!(fused[0].chunk.start_line, 10);
        assert_eq!(fused[0].score, 1.0, "fused scores are re-normalised");
        assert_eq!(fused[1].chunk.start_line, 1);
    }

    #[test]
    fn fuse_groups_keeps_distinct_chunks_of_one_file() {
        // Multi-query exists to reach the second relevant span in a file, so
        // per-file aggregation must not swallow it.
        let a = vec![budget_chunk(1, 5)];
        let b = vec![budget_chunk(90, 95)];
        let fused = fuse_groups(&[a, b], 10);
        assert_eq!(fused.len(), 2);
    }

    #[test]
    fn fuse_groups_honours_top_k_and_single_group() {
        let a = vec![budget_chunk(1, 5), budget_chunk(10, 15), budget_chunk(20, 25)];
        let fused = fuse_groups(&[a.clone()], 2);
        assert_eq!(fused.len(), 2);
        assert_eq!(fused[0].chunk.start_line, 1, "one group keeps its own order");
        assert_eq!(fused[1].chunk.start_line, 10);
    }

    #[test]
    fn line_budget_skips_oversized_and_backfills() {        let results = vec![
            budget_chunk(1, 100),  // 100 行，装得下
            budget_chunk(200, 500), // 301 行，超剩余预算 → 跳过
            budget_chunk(600, 650), // 51 行，回填
        ];
        let kept = fit_results_to_line_budget(results, 160);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].chunk.start_line, 1);
        assert_eq!(kept[1].chunk.start_line, 600);
    }

    #[test]
    fn line_budget_zero_is_noop_and_order_preserved() {
        let results = vec![budget_chunk(5, 10), budget_chunk(1, 3)];
        let kept = fit_results_to_line_budget(results.clone(), 0);
        assert_eq!(kept.len(), 2);
        let kept = fit_results_to_line_budget(results, 4);
        assert_eq!(kept.len(), 1);
        // 首个结果 6 行超预算被跳过，3 行的次位结果回填——rank 序保持。
        assert_eq!(kept[0].chunk.start_line, 1);
    }

    #[test]
    fn anchor_span_picks_contiguous_cluster_with_context_pad() {
        let mut scores = vec![0.0; 120];
        scores[40] = 2.0;
        scores[41] = 5.0;
        scores[42] = 1.0;
        let (lo, hi) = select_anchor_span(&scores).expect("anchor hit must yield span");
        assert_eq!(lo, 40 - ANCHOR_CONTEXT_LINES);
        assert_eq!(hi, 42 + ANCHOR_CONTEXT_LINES);
    }

    #[test]
    fn anchor_span_none_without_matches() {
        assert!(select_anchor_span(&[0.0; 30]).is_none());
        assert!(select_anchor_span(&[]).is_none());
    }

    #[test]
    fn anchor_span_enforces_minimum_and_budget() {
        let mut scores = vec![0.0; 400];
        scores[200] = 3.0;
        let (lo, hi) = select_anchor_span(&scores).unwrap();
        assert_eq!(hi - lo + 1, 2 * ANCHOR_CONTEXT_LINES + 1);
        // Dense chain wider than the budget collapses to the capped window
        // centered on the peak.
        for (index, slot) in scores.iter_mut().enumerate() {
            if (20..300).contains(&index) {
                *slot = 1.0;
            }
        }
        scores[160] = 5.0;
        let (lo, hi) = select_anchor_span(&scores).unwrap();
        assert_eq!(hi - lo + 1, MAX_REGION_LINES);
        assert!(lo <= 160 && hi >= 160);
    }

    #[test]
    fn contains_identifier_respects_word_boundaries() {
        assert!(contains_identifier("let username = 1;", "username"));
        assert!(!contains_identifier("let username = 1;", "user"));
        assert!(contains_identifier("self.user.fetch();", "user"));
        assert!(contains_identifier(
            "return parse_expr(node);",
            "parse_expr"
        ));
    }

    #[test]
    fn error_messages_disable_path_scoring() {
        assert_eq!(path_score_weight("request failed with unknown field"), 0.0);
    }

    #[test]
    fn exception_concepts_keep_path_scoring() {
        assert_eq!(
            path_score_weight("argument validation helpers and exception rules"),
            PATH_SCORE_WEIGHT
        );
    }

    #[test]
    fn mixed_chinese_questions_keep_balanced_path_scoring() {
        assert_eq!(
            path_score_weight("search \u{5982}\u{4f55}\u{5904}\u{7406}"),
            PATH_SCORE_WEIGHT
        );
    }
}

#[allow(clippy::too_many_arguments)]
/// Fuse the focused view (title + code spans + identifiers) into the combined
/// chunk scores with the same alpha weighting, then union-max so candidates
/// found by either view are all retained (recall-preserving, per the handoff
/// note: never replace the full-issue query before candidate generation).
#[allow(clippy::too_many_arguments)]
fn merge_focused_view(
    combined: &mut HashMap<usize, f64>,
    focused: &str,
    encoder: &StaticEncoder,
    semantic_index: &SemanticIndex,
    bm25_index: &Bm25Index,
    chunks: &[Chunk],
    selector: Option<&[usize]>,
    candidate_count: usize,
    alpha_weight: f64,
) {
    let mut semantic_scores: HashMap<usize, f64> = HashMap::new();
    if let Ok(embedding) = encoder.encode_single(&semantic_query(focused)) {
        for (idx, dist) in semantic_index.query(&embedding, candidate_count, selector) {
            semantic_scores.insert(idx, (1.0 - dist) as f64);
        }
    }
    let mut bm25_scores: HashMap<usize, f64> = HashMap::new();
    let tokens = expand_query_tokens(&tokenize_query(focused));
    if !tokens.is_empty() {
        let mask = selector_to_mask(selector, chunks.len());
        let raw_scores = bm25_index.get_scores(&tokens, mask.as_deref());
        for (i, &score) in raw_scores.iter().enumerate().filter(|(_, &s)| s > 0.0) {
            bm25_scores.insert(i, score as f64);
        }
    }
    let norm_semantic = normalize_scores(&semantic_scores);
    let norm_bm25 = normalize_scores(&bm25_scores);
    let indices: std::collections::HashSet<usize> = norm_semantic
        .keys()
        .chain(norm_bm25.keys())
        .copied()
        .collect();
    for idx in indices {
        let sem = norm_semantic.get(&idx).copied().unwrap_or(0.0);
        let lex = norm_bm25.get(&idx).copied().unwrap_or(0.0);
        let focused_score = alpha_weight * sem + (1.0 - alpha_weight) * lex;
        match combined.get(&idx) {
            Some(&full_score) => {
                // Promote an already-ranked candidate only when the focused
                // view's lexical evidence actually fires on it; semantic-only
                // warmth is too weak a reason to displace stable Top-5 ranks.
                if lex > 0.0 {
                    let promoted = focused_score * FOCUSED_VIEW_WEIGHT;
                    if promoted > full_score {
                        combined.insert(idx, promoted);
                    }
                }
            }
            None => {
                combined.insert(idx, focused_score * FOCUSED_NOVEL_BASE);
            }
        }
    }
}

// Emitted regions are capped so explorers do not exhaust a reader's line
// budget with one verbose chunk; ranking itself is untouched.
const MAX_REGION_LINES: usize = 150;
const REGION_WINDOW_LINES: usize = 96;
const REGION_WINDOW_STEP: usize = 48;
const MAX_WINDOWS_PER_CHUNK: usize = 12;
const SEMANTIC_TRIM_RESULTS: usize = 5;
// Anchor-driven span selection. Ground-truth core regions in SWE-Explore are
// tiny (p50 = 5 lines), so the span hugs contiguous anchored lines plus a
// small context pad instead of a fixed window; without any anchored line the
// embedding-window fallback below takes over.
const ANCHOR_MIN_SPAN_LINES: usize = 28;
const ANCHOR_CONTEXT_LINES: usize = 14;
// A declaration line whose name is named in the issue is stronger evidence
// than a text mention of the same word elsewhere in the file.
const SYMBOL_DECLARATION_BONUS: f64 = 2.0;
// The dominant anchor chain must carry this share of the chunk's total
// anchor mass; otherwise the anchors are scattered (e.g. the same identifier
// in error strings or unrelated definitions) and the embedding window is
// the safer span selector.
const ANCHOR_MIN_CHAIN_SHARE: f64 = 0.45;

fn cosine_similarity(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
    let norm_a = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a < 1e-12 || norm_b < 1e-12 {
        return 0.0;
    }
    a.dot(b) / (norm_a * norm_b)
}

/// Sliding embedding windows for one oversized chunk; consumed by the
/// fallback path of `refine_result_regions` when no lexical anchor matches.
fn collect_result_windows(result: &SearchResult) -> Vec<String> {
    let chunk = &result.chunk;
    let chunk_lines = chunk.end_line.saturating_sub(chunk.start_line) + 1;
    if chunk_lines <= MAX_REGION_LINES {
        return Vec::new();
    }
    let lines: Vec<&str> = chunk.content.lines().collect();
    let mut texts = Vec::new();
    let mut index = 0usize;
    while index < lines.len() && texts.len() < MAX_WINDOWS_PER_CHUNK {
        let end_index = (index + REGION_WINDOW_LINES).min(lines.len());
        texts.push(lines[index..end_index].join(" "));
        index += REGION_WINDOW_STEP;
    }
    texts
}

/// Boundary-aware containment: `needle` must not be embedded in a larger
/// identifier, otherwise short anchors like `user` would light up every line
/// containing `username`.
fn contains_identifier(line: &str, needle: &str) -> bool {
    fn is_word_char(c: char) -> bool {
        c.is_alphanumeric() || c == '_'
    }
    let mut from = 0usize;
    while let Some(offset) = line[from..].find(needle) {
        let start = from + offset;
        let end = start + needle.len();
        let before_ok = line[..start]
            .chars()
            .next_back()
            .map_or(true, |c| !is_word_char(c));
        let after_ok = line[end..]
            .chars()
            .next()
            .map_or(true, |c| !is_word_char(c));
        if before_ok && after_ok {
            return true;
        }
        from = end;
    }
    false
}

/// Weight anchors by corpus rarity of their indexed parts (the lowercase,
/// split tokens `tokenize_query` produces) so generic words mentioned in an
/// issue cannot dominate span selection.
fn anchor_weights(terms: &[String], bm25_index: &Bm25Index) -> Vec<(String, f64)> {
    terms
        .iter()
        .map(|term| {
            let weight: f64 = split_identifier(term)
                .iter()
                .filter_map(|part| bm25_index.idf_of(part))
                .sum();
            (term.clone(), if weight > 0.0 { weight } else { 1.0 })
        })
        .collect()
}

fn anchor_line_scores(lines: &[&str], anchors: &[(String, f64)]) -> Vec<f64> {
    lines
        .iter()
        .map(|line| {
            anchors
                .iter()
                .filter(|(term, _)| contains_identifier(line, term))
                .map(|(_, weight)| weight)
                .sum()
        })
        .collect()
}

/// Tightest span around the densest contiguous run of anchored lines, padded
/// by context lines on both sides and clamped to the region budget. Returns
/// relative inclusive line indices, or `None` when no line matches any
/// anchor (callers fall back to the embedding window).
fn select_anchor_span(scores: &[f64]) -> Option<(usize, usize)> {
    let (peak, &peak_score) = scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))?;
    if peak_score <= 0.0 {
        return None;
    }
    let mut lo = peak;
    while lo > 0 && scores[lo - 1] > 0.0 {
        lo -= 1;
    }
    let mut hi = peak;
    while hi + 1 < scores.len() && scores[hi + 1] > 0.0 {
        hi += 1;
    }
    // Concentration gate: a dominant chain is trustworthy lexical evidence,
    // scattered anchors are not.
    let total: f64 = scores.iter().sum();
    let chain: f64 = scores[lo..=hi].iter().sum();
    if total <= 0.0 || chain < total * ANCHOR_MIN_CHAIN_SHARE {
        return None;
    }
    lo = lo.saturating_sub(ANCHOR_CONTEXT_LINES);
    hi = (hi + ANCHOR_CONTEXT_LINES).min(scores.len() - 1);
    // An oversized chain re-centers on the peak rather than dropping one side;
    // the asymmetric split keeps the capped window at exactly the budget.
    if hi - lo + 1 > MAX_REGION_LINES {
        let before = (MAX_REGION_LINES - 1) / 2;
        let after = MAX_REGION_LINES - 1 - before;
        lo = peak.saturating_sub(before);
        hi = (peak + after).min(scores.len() - 1);
    }
    let min_span = ANCHOR_MIN_SPAN_LINES.min(scores.len());
    while hi - lo + 1 < min_span && (lo > 0 || hi + 1 < scores.len()) {
        if lo == 0 {
            hi += 1;
        } else if hi + 1 == scores.len() {
            lo -= 1;
        } else if scores[lo - 1] >= scores[hi + 1] {
            lo -= 1;
        } else {
            hi += 1;
        }
    }
    Some((lo, hi))
}

/// Refine emitted spans for the top results. Chunks with lexical anchor hits
/// take an anchor-driven span directly at zero encoding cost; the rest share
/// one batched encode call over sliding windows. Only the first
/// `SEMANTIC_TRIM_RESULTS` entries are refined: the SWE-Explore protocol and
/// every region metric read exactly these five, while deeper results keep
/// their full chunk span.
fn refine_result_regions(
    results: &mut [SearchResult],
    encoder: &StaticEncoder,
    query_embedding: &Array1<f32>,
    anchors: &[(String, f64)],
) {
    let limit = results.len().min(SEMANTIC_TRIM_RESULTS);
    if std::env::var_os("SEMBLE_RS_TIMING").is_some() {
        let oversized: usize = results.iter().take(limit)
            .filter(|r| r.chunk.end_line.saturating_sub(r.chunk.start_line) + 1 > MAX_REGION_LINES)
            .count();
        eprintln!("[semble_rs timing] refine_scan top5={limit} oversized={oversized}");
    }
    let mut window_texts: Vec<String> = Vec::new();
    let mut window_ranges: Vec<(usize, usize, usize)> = Vec::new();
    // Spans are applied after the scan: the iterator borrows `results`
    // immutably, so assignments must wait until the pass ends.
    let mut anchor_spans: Vec<(usize, usize, usize)> = Vec::new();
    for (position, result) in results.iter().enumerate().take(limit) {
        let chunk = &result.chunk;
        let chunk_lines = chunk.end_line.saturating_sub(chunk.start_line) + 1;
        if chunk_lines <= MAX_REGION_LINES {
            continue;
        }
        let lines: Vec<&str> = chunk.content.lines().collect();
        let mut scores = anchor_line_scores(&lines, anchors);
        // Declaration lines for symbols the issue names outright get a bonus:
        // the tree says "defined here", text matching only says "mentioned".
        for (name, line) in chunk.symbols.iter().zip(&chunk.symbol_lines) {
            if let Some((_, weight)) = anchors.iter().find(|(term, _)| term == name) {
                let rel = line.saturating_sub(chunk.start_line);
                if rel < scores.len() {
                    scores[rel] += weight * SYMBOL_DECLARATION_BONUS;
                }
            }
        }
        if let Some((lo, hi)) = select_anchor_span(&scores) {
            anchor_spans.push((position, lo, hi));
            continue;
        }
        let start = window_texts.len();
        window_texts.extend(collect_result_windows(result));
        if window_texts.len() > start {
            window_ranges.push((position, start, window_texts.len()));
        }
    }
    for (position, lo, hi) in anchor_spans {
        let chunk_start_line = results[position].chunk.start_line;
        results[position].chunk.start_line = chunk_start_line + lo;
        results[position].chunk.end_line = chunk_start_line + hi;
    }
    if window_texts.is_empty() {
        return;
    }
    let trim_started = std::time::Instant::now();
    let window_count = window_texts.len();
    let embeddings = match encoder.encode_batch(&window_texts) {
        Ok(embeddings) if embeddings.nrows() == window_texts.len() => embeddings,
        _ => return,
    };
    for (position, start, end) in window_ranges {
        let mut best_similarity = f32::NEG_INFINITY;
        let mut best_window = start;
        for (window, embedding) in embeddings
            .rows()
            .into_iter()
            .enumerate()
            .take(end)
            .skip(start)
        {
            let similarity = cosine_similarity(&embedding.to_owned(), query_embedding);
            if similarity > best_similarity {
                best_similarity = similarity;
                best_window = window;
            }
        }
        if !best_similarity.is_finite() {
            continue;
        }
        let chunk_start_line = results[position].chunk.start_line;
        let chunk_end_line = results[position].chunk.end_line;
        let content_lines = results[position].chunk.content.lines().count();
        let window_start_line = best_window * REGION_WINDOW_STEP;
        let abs_start = chunk_start_line + window_start_line;
        let abs_end =
            chunk_start_line + (window_start_line + REGION_WINDOW_LINES).min(content_lines) - 1;
        let half_slack = (MAX_REGION_LINES - REGION_WINDOW_LINES) / 2;
        results[position].chunk.start_line =
            abs_start.saturating_sub(half_slack).max(chunk_start_line);
        results[position].chunk.end_line = (abs_end + half_slack).min(chunk_end_line);
    }
}

pub fn search_hybrid(
    query: &str,
    encoder: &StaticEncoder,
    semantic_index: &SemanticIndex,
    bm25_index: &Bm25Index,
    chunks: &[Chunk],
    top_k: usize,
    alpha: Option<f64>,
    selector: Option<&[usize]>,
    graph: Option<&DependencyGraph>,
    file_chunk_map: &HashMap<String, Vec<usize>>,
    path_stats: &PathStats,
) -> Vec<SearchResult> {
    let alpha_weight = resolve_alpha(query, alpha);
    let query_started = std::time::Instant::now();
    let mut last_mark = query_started;
    let mut mark = |label: &str| {
        if std::env::var_os("SEMBLE_RS_TIMING").is_some() {
            let now = std::time::Instant::now();
            eprintln!(
                "[semble_rs timing] q_{label}=+{}ms total={}ms",
                (now - last_mark).as_millis(),
                (now - query_started).as_millis()
            );
            last_mark = now;
        }
    };
    // Long issue-style queries explore under a line budget, so their emitted
    // regions are trimmed around query matches; short queries keep full chunks.
    let focused_view = extract_focused_query(query);
    // Keep a wider candidate pool than the final result count.  A file may
    // have many chunks, and a narrow chunk-level pool can exclude the only
    // relevant chunk before file-level reranking has a chance to select it.
    // SEMBLE_POOL overrides for fusion-depth experiments (original v0.5.5
    // used top_k*5; deeper pools change RRF rank dynamics).
    let candidate_count = std::env::var("SEMBLE_POOL")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| top_k.saturating_mul(10).max(200));

    let semantic_text = semantic_query(query);
    let query_embedding = match encoder.encode_single(&semantic_text) {
        Ok(e) => e,
        Err(_) => {
            return search_bm25(query, bm25_index, chunks, top_k, selector);
        }
    };
    mark("encode_query");
    let semantic_results = semantic_index.query(&query_embedding, candidate_count, selector);
    mark("semantic_scan");
    let semantic_scores: HashMap<usize, f64> = semantic_results
        .iter()
        .map(|&(idx, dist)| (idx, (1.0 - dist) as f64))
        .collect();
    let tokens = expand_query_tokens(&tokenize_query(query));
    // Lexical-evidence-adaptive semantic weight. BM25 only carries real
    // evidence when the query's matched tokens are RARE in the corpus
    // (identifiers); matches on common vocabulary are noise that suppresses
    // semantic winners on concept-mismatch queries. Evidence = mean
    // normalized IDF of the query tokens (absent tokens count 0), and the
    // fusion weight shifts toward the semantic channel as evidence drops.
    // Identifier-rich queries keep the query-class alpha untouched. Measured
    // on the cosqa dev500 split.
    let idf_span = (bm25_index.num_docs() as f64).ln().max(1.0);
    let evidence: f64 = if tokens.is_empty() {
        1.0
    } else {
        tokens
            .iter()
            .filter_map(|t| bm25_index.idf_of(t.as_str()))
            .map(|idf| ((idf - 1.0) / idf_span).clamp(0.0, 1.0))
            .sum::<f64>()
            / tokens.len() as f64
    };
    let alpha_weight = if is_symbol_query(query)
        || crate::tokens::contains_cjk_or_hangul(query)
        || std::env::var("SEMBLE_ADAPTIVE_ALPHA").ok().as_deref() == Some("off")
    {
        // Symbol lookups live on exact lexical matches, and CJK queries rely
        // on BM25 + expansion ordering (the static code model's Chinese
        // semantic channel is its weakest; measured top-1 regressions on zh
        // queries when shifting weight to it).
        alpha_weight
    } else {
        let gain = std::env::var("SEMBLE_ADAPTIVE_ALPHA_GAIN")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.2);
        if gain <= 0.0 || tokens.is_empty() {
            alpha_weight
        } else {
            (alpha_weight + (1.0 - alpha_weight) * (1.0 - evidence) * gain).min(0.95)
        }
    };
    // Rank order for RRF: BM25 candidates sorted by descending score.
    let mut bm25_ranked: Vec<usize> = Vec::new();
    let bm25_scores: HashMap<usize, f64> = if !tokens.is_empty() {
        let mask = selector_to_mask(selector, chunks.len());
        let raw_scores = bm25_index.get_scores(&tokens, mask.as_deref());
        let mut indexed: Vec<(usize, f64)> = raw_scores
            .iter()
            .enumerate()
            .filter(|(_, &s)| s > 0.0)
            .map(|(i, &s)| (i, s as f64))
            .collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        indexed.truncate(candidate_count);
        bm25_ranked = indexed.iter().map(|&(idx, _)| idx).collect();
        indexed.into_iter().collect()
    } else {
        HashMap::new()
    };

    mark("bm25_scan");
    let norm_semantic = normalize_scores(&semantic_scores);
    let norm_bm25 = normalize_scores(&bm25_scores);

    // SEMBLE_FUSION=rrf switches score interpolation to weighted reciprocal
    // rank fusion. Measured 2026-08-24: plain weighted RRF (k=60) scored
    // 0.1932 vs 0.1984 min-max interp on CosQA - rank fusion loses the
    // magnitude information that z-scored interpolation exploits. Kept as a
    // diagnostic switch; do not enable in production without new evidence.
    let use_rrf = std::env::var("SEMBLE_FUSION").ok().as_deref() == Some("rrf");
    let mut combined: HashMap<usize, f64> = if use_rrf {
        let mut fused: HashMap<usize, f64> = HashMap::new();
        for (rank, &(idx, _)) in semantic_results.iter().enumerate() {
            *fused.entry(idx).or_insert(0.0) +=
                alpha_weight / (RRF_K + rank as f64 + 1.0);
        }
        for (rank, &idx) in bm25_ranked.iter().enumerate() {
            *fused.entry(idx).or_insert(0.0) +=
                (1.0 - alpha_weight) / (RRF_K + rank as f64 + 1.0);
        }
        fused
    } else {
        let all_indices: std::collections::HashSet<usize> = norm_semantic
            .keys()
            .chain(norm_bm25.keys())
            .cloned()
            .collect();
        let mut interp: HashMap<usize, f64> = HashMap::new();
        for idx in all_indices {
            let sem = norm_semantic.get(&idx).copied().unwrap_or(0.0);
            let bm = norm_bm25.get(&idx).copied().unwrap_or(0.0);
            interp.insert(idx, alpha_weight * sem + (1.0 - alpha_weight) * bm);
        }
        interp
    };
    // L1 multi-query fusion (SEMBLE_MULTIQUERY=on): score keyword-tail and
    // stopword-stripped reformulations through the same two channels and add
    // them as decaying bonuses ON TOP of the primary z-scored map. Replacing
    // the primary with rank votes (client-side PoC style) lost magnitude
    // information and measured -3.2pt in-process; additive bonuses keep the
    // primary intact while letting variants break ties and surface misses.
    let mut combined: HashMap<usize, f64> =
        if std::env::var("SEMBLE_MULTIQUERY").ok().as_deref() == Some("on") {
            let mut variant_maps: Vec<HashMap<usize, f64>> = Vec::new();
            for variant in query_variants(query) {
                if variant == query {
                    continue;
                }
                if std::env::var_os("SEMBLE_DEBUG_MULTIQUERY").is_some() {
                    eprintln!("[multiquery] variant={variant:?}");
                }
                if let Ok(v_emb) = encoder.encode_single(&variant) {
                    let v_semantic: HashMap<usize, f64> = semantic_index
                        .query(&v_emb, candidate_count, selector)
                        .iter()
                        .map(|&(idx, dist)| (idx, (1.0 - dist) as f64))
                        .collect();
                    let v_norm_sem = normalize_scores(&v_semantic);
                    let v_tokens = expand_query_tokens(&tokenize_query(&variant));
                    let v_bm25: HashMap<usize, f64> = if v_tokens.is_empty() {
                        HashMap::new()
                    } else {
                        let mask = selector_to_mask(selector, chunks.len());
                        let raw = bm25_index.get_scores(&v_tokens, mask.as_deref());
                        raw.iter()
                            .enumerate()
                            .filter(|(_, &s)| s > 0.0)
                            .map(|(i, &s)| (i, s as f64))
                            .collect()
                    };
                    let v_norm_bm25 = normalize_scores(&v_bm25);
                    let v_norm_semantic = v_norm_sem;
                    let all_idx: std::collections::HashSet<usize> = v_norm_semantic
                        .keys()
                        .chain(v_norm_bm25.keys())
                        .cloned()
                        .collect();
                    let mut v_map: HashMap<usize, f64> = HashMap::new();
                    for idx in all_idx {
                        let sem = v_norm_semantic.get(&idx).copied().unwrap_or(0.0);
                        let bm = v_norm_bm25.get(&idx).copied().unwrap_or(0.0);
                        v_map.insert(idx, alpha_weight * sem + (1.0 - alpha_weight) * bm);
                    }
                    if std::env::var_os("SEMBLE_DEBUG_MULTIQUERY").is_some() {
                        let mut top: Vec<(usize, f64)> =
                            v_map.iter().map(|(&i, &v)| (i, v)).collect();
                        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                        let names: Vec<String> = top
                            .iter()
                            .take(5)
                            .map(|(i, v)| format!("{}={v:.3}", chunks[*i].file_path))
                            .collect();
                        eprintln!("[multiquery] v_map top: {names:?}");
                    }
                    if !v_map.is_empty() {
                        variant_maps.push(v_map);
                    }
                }
            }
            // Additive decaying bonus: rank-0 gets +MULTIQUERY_BONUS, decaying
            // linearly to 0 across the variant's candidate pool. Primary
            // z-score dynamics stay untouched.
            for v_map in &variant_maps {
                let n = v_map.len().max(1);
                let mut ranked: Vec<(usize, f64)> =
                    v_map.iter().map(|(&i, &v)| (i, v)).collect();
                ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                for (rank, (idx, _)) in ranked.iter().enumerate() {
                    let bonus = MULTIQUERY_BONUS * (1.0 - rank as f64 / n as f64);
                    *combined.entry(*idx).or_insert(0.0) += bonus;
                }
            }
            combined
        } else {
            combined
        };

    // File-level evidence aggregation: users read files, not chunks. When
    // several chunks of one file each match moderately, the file is relevant
    // even if no single chunk wins its section of the pool. Sum each file's
    // top-3 fused scores, min-max normalize across candidate files, and pour
    // a small multiple back onto every chunk of that file. Measured flat on
    // cosqa dev500 (single-chunk-dominated corpus) - default off, kept as a
    // SEMBLE_FILE_EVIDENCE knob for multi-chunk repos.
    let file_evidence_w = std::env::var("SEMBLE_FILE_EVIDENCE")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.0);
    if file_evidence_w > 0.0 && !file_chunk_map.is_empty() {
        let mut file_evidence: Vec<(&String, f64)> = file_chunk_map
            .iter()
            .filter_map(|(file, idxs)| {
                let mut top: Vec<f64> = idxs
                    .iter()
                    .filter_map(|i| combined.get(i).copied())
                    .collect();
                if top.is_empty() {
                    return None;
                }
                top.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                top.truncate(3);
                Some((file, top.iter().sum()))
            })
            .collect();
        if let Some(&(_, max_ev)) = file_evidence.iter().max_by(|a, b| {
            a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
        }) {
            if max_ev > 0.0 {
                file_evidence.sort_by(|a, b| a.0.cmp(b.0));
                for (file, ev) in file_evidence {
                    let share = (ev / max_ev) * file_evidence_w;
                    for idx in &file_chunk_map[file] {
                        if combined.contains_key(idx) {
                            *combined.get_mut(idx).unwrap() += share;
                        }
                    }
                }
            }
        }
    }

    // Artifact-intent second pass: weak-evidence artifacts (DDL, configs,
    // docs) often miss the fused candidate pool entirely, so the intent boost
    // in rerank would never see them. When the query asks for an artifact,
    // run a BM25 pass restricted to matching extensions and inject its best
    // hits at a floor relative to the current best combined score.
    // CJK alias concepts ("变更历史" → CHANGELOG) feed the same path:
    // alias stems join the BM25 token set for the restricted pass, and the
    // concept maps to matching extensions, so a Chinese query can reach
    // CHANGELOG.md whose surface tokens it does not share (offline stand-in
    // for OCE's LLM filename-variant rewriting). Semantics-only changes
    // (query_variants bonus) stay active for non-artifact concepts.
    let alias_active = std::env::var("SEMBLE_CJK_ALIAS").ok().as_deref() != Some("off");
    mark("fuse");
    let alias_exts: Option<&'static [&'static str]> = if alias_active {
        cjk_filename_alias_exts(query)
    } else {
        None
    };
    let artifact_exts = crate::ranking::penalties::artifact_intent_extensions(query).or(alias_exts);
    if let Some(exts) = artifact_exts {
        if !tokens.is_empty() {
            let mut mask = vec![false; chunks.len()];
            for (idx, chunk) in chunks.iter().enumerate() {
                if exts.contains(&crate::ranking::penalties::path_extension(
                    chunk.file_path.as_str(),
                )) {
                    mask[idx] = true;
                }
            }
            // Filename stems carry the strongest signal for artifact queries
            // ("MySQL 建表脚本" -> new-wl-t_mysql.sql): DDL/YAML content shares
            // almost no surface tokens with the NL query, but the file name
            // usually does. Score stems against the expanded query tokens.
            use std::collections::HashSet as _HashSet;
            let mut qtokens = tokens.clone();
            if alias_active {
                if let Some(alias_stems) = cjk_filename_alias_stems(query) {
                    for stem in alias_stems.split_whitespace() {
                        let s = stem.to_ascii_lowercase();
                        if !qtokens.contains(&s) {
                            qtokens.push(s);
                        }
                    }
                }
            }
            let qset: _HashSet<String> = qtokens.iter().cloned().collect();
            let mut matches: Vec<(usize, usize)> = Vec::new();
            for (idx, chunk) in chunks.iter().enumerate() {
                let fp = chunk.file_path.as_str();
                let name = fp.rsplit('/').next().unwrap_or(fp);
                if !exts.contains(&crate::ranking::penalties::path_extension(name)) {
                    continue;
                }
                let stem = name.rsplit_once('.').map(|(b, _)| b).unwrap_or(name);
                let overlap = crate::tokens::split_identifier(stem)
                    .into_iter()
                    .filter(|tok| qset.contains(&tok.to_ascii_lowercase()))
                    .count();
                if overlap > 0 {
                    matches.push((idx, overlap));
                }
            }
            if std::env::var("SEMBLE_DEBUG_ARTIFACT").is_ok() {
                eprintln!(
                    "[artifact] exts={:?} stem_hits={} top={:?}",
                    exts,
                    matches.len(),
                    matches
                        .iter()
                        .take(3)
                        .map(|(i, ov)| (chunks[*i].file_path.clone(), *ov))
                        .collect::<Vec<_>>()
                );
            }
            if !matches.is_empty() {
                matches.sort_by(|a, b| b.1.cmp(&a.1));
                let best_combined = combined.values().copied().fold(0.0_f64, f64::max);
                let floor = best_combined * ARTIFACT_INTENT_INJECT_FLOOR;
                for &(idx, _) in matches.iter().take(5) {
                    let entry = combined.entry(idx).or_insert(0.0);
                    if *entry < floor {
                        *entry = floor;
                    }
                }
            }
        }
    }

    if let Some(focused) = focused_view.as_deref() {
        merge_focused_view(
            &mut combined,
            focused,
            encoder,
            semantic_index,
            bm25_index,
            chunks,
            selector,
            candidate_count,
            alpha_weight,
        );
    }

    // Use the controlled projection only for whitespace-based candidate
    // boosts. BM25, path scoring, and displayed match lines retain the user's
    // original query so translation cannot erase exact lexical evidence.
    mark("focused_merge");
    let ranking_query = semantic_text;
    apply_query_boost(&mut combined, &ranking_query, chunks);
    mark("boost_query");
    boost_sibling_chunks(&mut combined, chunks, &ranking_query);
    mark("boost_sibling");

    if let Some(g) = graph {
        boost_from_graph(&mut combined, chunks, file_chunk_map, g);
    }
    mark("boosts");

    if std::env::var_os("SEMBLE_DEBUG_MULTIQUERY").is_some() {
        let mut dbg: Vec<String> = combined
            .iter()
            .map(|(i, v)| format!("{}={v:.3}", chunks[*i].file_path))
            .collect();
        dbg.sort();
        eprintln!("[multiquery] combined before aggregate: {dbg:?}");
    }
    let aggregated = aggregate_file_scores(&combined, chunks);
    let best_aggregate = aggregated.values().copied().fold(0.0, f64::max);
    let path_scores = if is_symbol_query(query) {
        HashMap::new()
    } else {
        file_path_scores_with_stats(query, path_stats)
    };
    let path_weight = path_score_weight(query);
    let version_scores = file_version_scores_with_stats(query, path_stats);
    let candidate_paths = aggregated
        .keys()
        .map(|&idx| chunks[idx].file_path.as_str())
        .collect::<Vec<_>>();
    let filename_scores = filename_path_scores(query, &candidate_paths);
    let action_filename_scores = action_filename_path_scores(query, &candidate_paths);
    // The issue-path map is only read for candidate paths; dedup keeps the
    // per-path lowercase work proportional to unique candidate files.
    let mut seen_candidate_paths: std::collections::HashSet<&str> =
        std::collections::HashSet::with_capacity(candidate_paths.len());
    let unique_candidate_paths: Vec<&str> = candidate_paths
        .iter()
        .copied()
        .filter(|p| seen_candidate_paths.insert(p))
        .collect();
    let issue_path_scores_map =
        issue_file_path_scores_for_paths(query, &unique_candidate_paths);
    let mut combined: HashMap<usize, f64> = aggregated
        .into_iter()
        .map(|(idx, score)| {
            let evidence = if best_aggregate > 0.0 {
                score / best_aggregate
            } else {
                0.0
            };
            let path_score = agent_contract_path_score(
                query,
                &chunks[idx].file_path,
                path_scores
                    .get(chunks[idx].file_path.as_str())
                    .copied()
                    .unwrap_or(0.0),
                evidence,
            );
            let api_path_score = api_intent_path_score(query, &chunks[idx].file_path);
            let identifier_score = identifier_path_score(query, &chunks[idx].file_path);
            let language_score = language_path_score(query, &chunks[idx].file_path);
            let filename_score = filename_scores
                .get(chunks[idx].file_path.as_str())
                .copied()
                .unwrap_or(0.0);
            let action_filename_score = action_filename_scores
                .get(chunks[idx].file_path.as_str())
                .copied()
                .unwrap_or(0.0);
            let module_overview_score = module_overview_path_score(query, &chunks[idx].file_path);
            let default_transform_score =
                default_transform_path_score(query, &chunks[idx].file_path);
            let focused_intent_score = focused_intent_path_score(query, &chunks[idx].file_path);
            let version_score = version_scores
                .get(chunks[idx].file_path.as_str())
                .copied()
                .unwrap_or(0.0);
            let variant_score = version_variant_path_score(
                query,
                &chunks[idx].file_path,
                !version_scores.is_empty(),
            );
            let issue_path_score = issue_path_scores_map
                .get(chunks[idx].file_path.as_str())
                .copied()
                .unwrap_or(0.0);
            // Demo-tree demotion only for long issue-style queries, where
            // repair-target intent is meaningful.
            let demo_penalty = if focused_view.is_some() {
                demo_tree_penalty(query, &chunks[idx].file_path)
            } else {
                0.0
            };
            // Path/intent heuristics are priors, not evidence. On long issue
            // queries they were measured to overfit SWE-tuned weights: literal
            // filename matches outcompeted targets on non-SWE repos, so the
            // family is scaled down there (0.5 picked by held-out sweep:
            // openclaw-en 47.3->52.8%, jcfx-en 41.3->43.7%; 0.25 regresses).
            // Short/symbol queries keep full strength - they are the primary
            // signal source for bare identifier lookups.
            let long_query = focused_view.is_some();
            let heuristic_scale = std::env::var("SEMBLE_HEURISTIC_SCALE")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(if long_query { 0.5 } else { 1.0 });
            (
                idx,
                evidence
                    + heuristic_scale
                        * (path_weight * path_score
                            + API_INTENT_PATH_WEIGHT * api_path_score
                            + IDENTIFIER_PATH_WEIGHT * identifier_score
                            + LANGUAGE_PATH_WEIGHT * language_score
                            + FILENAME_PATH_WEIGHT * filename_score
                            + ACTION_FILENAME_PATH_WEIGHT * action_filename_score
                            + MODULE_OVERVIEW_PATH_WEIGHT * module_overview_score
                            + DEFAULT_TRANSFORM_PATH_WEIGHT * default_transform_score
                            + FOCUSED_INTENT_PATH_WEIGHT * focused_intent_score
                            + ISSUE_PATH_WEIGHT * issue_path_score
                            + demo_penalty
                            + VERSION_PATH_WEIGHT * version_score
                            + VERSION_VARIANT_PATH_WEIGHT * variant_score),
            )
        })
        .collect();
    mark("heuristics");

    // Diversification pool floor. Default 0 = historical behavior
    // (pool == top_k): a wider floor measured as pure churn on reg121
    // (3 up / 5 down, no hit1 change) and flat on dev500. Kept as a knob.
    let pool_floor = std::env::var("SEMBLE_DIV_POOL")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let ranked = rerank_topk(&combined, chunks, top_k.max(pool_floor), alpha_weight < 1.0, query);
    mark("rerank");

    // zg-style channel provenance: which of the two fusion channels actually
    // fired for each hit. Computed from the primary-channel maps before
    // heuristics ran, so multiquery/focused-view bonuses don't inflate it.
    let channels_of = |idx: usize| -> Option<String> {
        let sem = semantic_scores.contains_key(&idx);
        let lex = bm25_scores.contains_key(&idx);
        match (sem, lex) {
            (true, true) => Some("fts+vector".to_string()),
            (true, false) => Some("vector".to_string()),
            (false, true) => Some("fts".to_string()),
            (false, false) => None,
        }
    };

    let mut results: Vec<SearchResult> = ranked
        .into_iter()
        .map(|(idx, score)| {
            let match_lines = find_match_lines(&chunks[idx], query);
            SearchResult {
                chunk: chunks[idx].clone(),
                score,
                match_lines,
                channels: channels_of(idx),
            }
        })
        .collect();
    mark("match_lines");
    if focused_view.is_some() {
        let anchor_terms = extract_anchor_terms(query);
        let anchors = anchor_weights(&anchor_terms, bm25_index);
        refine_result_regions(&mut results, encoder, &query_embedding, &anchors);
    }
    mark("refine");

    let mut results = filter_low_scores(results);
    results.truncate(top_k.max(1));
    results
}
