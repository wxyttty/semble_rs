use std::collections::{HashMap, HashSet};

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
    PathSemanticIndex, version_variant_path_score,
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

/// Path-recall backfill (OCE path-index parity). Files whose path strongly
/// matches the query can miss the fused pool entirely when the query
/// vocabulary never overlaps file content - the classic failure is a
/// concept query over a Chinese-commented business repo, where neither
/// BM25 (no shared tokens) nor the mean-pooled vector (no concept
/// alignment) reaches a file whose *name* is the answer
/// (`ProxySendPrintForm.vue`, `CarryDtMapper.xml`). When the best path
/// score clears [`PATH_RECALL_MIN_SCORE`] and the file holds no pooled
/// chunk, its head chunk is injected at a floor of the current best fused
/// score so downstream boosts/penalties still rank it normally.
/// Skipped for symbol queries (exact lexical channels own those) and
/// no-ops naturally when path scores are empty (CJK queries whose alias
/// expansion added no path-like tokens). `SEMBLE_PATH_RECALL=off` disables.
const PATH_RECALL_MIN_SCORE: f64 = 0.6;
const PATH_RECALL_INJECT_FLOOR: f64 = 0.4;
/// Absolute cosine floor before a path-document score enters the min-max
/// pool. Below this, an index where every path is unrelated would still
/// mint a fake 1.0 and inject noise. Potion-code cosine sits ~0.2-0.4 for
/// unrelated pairs (measured 0.10-0.12 vs 0.35+ for aligned names); 0.25 keeps the channel to genuinely aligned names.
const PATH_SEM_MIN_COSINE: f64 = 0.25;
/// Rerank weight for the semantic path-document channel. Default 0: on
/// cc-switch (1000+ paths, long unrelated-cosine tail) the min-max score
/// minted fake winners and perturbed symbol queries (measured -8 pts
/// single-all). The channel's value is recall (backfill), not re-scoring;
/// sweep via SEMBLE_PATH_SEM_RERANK before enabling.
const PATH_SEM_WEIGHT: f64 = 0.0;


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

fn boost_sibling_chunks(
    scores: &mut HashMap<usize, f64>,
    chunks: &[Chunk],
    query: &str,
    selector: Option<&[usize]>,
) {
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
            // Scope discipline: the sibling boost admits new chunks into the
            // pool; a scope-excluded file must not re-enter through a
            // keyword match (same class as the graph-boost fix).
            if selector.is_none_or(|s| s.contains(&idx)) {
                scores.insert(idx, file_score * (0.8 + 0.2 * mc as f64));
            }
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
    selector: Option<&[usize]>,
) {
    if scores.is_empty() {
        return;
    }
    let max_score = scores.values().cloned().fold(f64::NEG_INFINITY, f64::max);
    if max_score <= 0.0 {
        return;
    }
    // Scope discipline (same class as the path-recall/artifact fixes): the
    // graph boost injects dependency/dependent chunks by file_chunk_map and
    // must not resurrect a scope-excluded file (measured: --glob '!auth.py'
    // re-entered via sessions.py's import edge).
    let in_scope = |idx: usize| selector.is_none_or(|s| s.contains(&idx));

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
                    if in_scope(idx) && !scores.contains_key(&idx) {
                        scores.insert(idx, boost * 0.5);
                    }
                }
            }
        }
        for dep_fp in dependents {
            for &idx in file_chunk_map.get(dep_fp).map(Vec::as_slice).unwrap_or(&[]) {
                if in_scope(idx) && !scores.contains_key(&idx) {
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
                expansion: false,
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
    for mut result in results {
        let span = result.chunk.end_line.saturating_sub(result.chunk.start_line) + 1;
        if span <= remaining {
            remaining -= span;
            kept.push(result);
            continue;
        }
        // Budget exhausted: stop. Stubs are not free — each costs one line —
        // so an unbounded tail would break the budget contract the option
        // name promises.
        if remaining == 0 {
            break;
        }
        // Budget overflow degrades instead of dropping (pi-fovea warm tier):
        // the agent keeps the ranked map — full precision for what fits, a
        // one-line signature stub for what does not. The stub cites the real
        // line span so a follow-up read lands exactly; match lines are
        // cleared because their content no longer ships. The stub consumes
        // one line of budget.
        let match_nums: Vec<usize> = result.match_lines.iter().map(|m| m.line).collect();
        let signature = crate::outline::extract_signature_near(
            &result.chunk.content,
            result.chunk.start_line,
            &match_nums,
        )
        .unwrap_or_default();
        result.chunk.content = format!(
            "(elided {}-{} under line budget) {}",
            result.chunk.start_line, result.chunk.end_line, signature
        );
        result.match_lines.clear();
        kept.push(result);
        remaining = remaining.saturating_sub(1);
    }
    kept
}

/// BM25 zero-hit abstention verdict: none of the query's tokens hit the
/// corpus vocabulary (empty BM25 scores) AND every result rode the vector
/// channel alone. Extracted from search_hybrid so the boundary cases are
/// unit-testable: symbol and CJK queries are exempt upstream; alias-expanded
/// queries keep BM25 hits (the expansion adds corpus tokens); a query whose
/// terms live only in docs keeps fts hits in the all-docs scope.
fn bm25_zero_hit_abstains(
    results: &[SearchResult],
    tokens: &[String],
    bm25_scores: &HashMap<usize, f64>,
) -> bool {
    (tokens.is_empty() || bm25_scores.is_empty())
        && results.iter().all(|r| r.channels.as_deref() != Some("fts"))
}

/// Case-insensitive word-boundary containment: `needle` occurs in `hay`
/// delimited by non-alphanumeric characters on both sides. Substring
/// containment would let "auth" cover "author" and inflate coverage.
fn word_contains(hay: &str, needle: &str) -> bool {
    let hay_l = hay.to_lowercase();
    let needle = needle.to_lowercase();
    let bytes = hay_l.as_bytes();
    let nb = needle.as_bytes();
    if nb.is_empty() || bytes.len() < nb.len() {
        return false;
    }
    // Underscore IS a boundary: the shared tokenizer splits
    // retry_with_backoff into retry/with/backoff, and coverage follows the
    // same semantics so its verdicts align with what BM25 actually matched.
    let boundary = |b: u8| !b.is_ascii_alphanumeric();
    let mut start = 0usize;
    while start + nb.len() <= bytes.len() {
        let pos = match hay_l[start..].find(&needle) {
            Some(p) => start + p,
            None => return false,
        };
        let end = pos + nb.len();
        let before_ok = pos == 0 || boundary(bytes[pos - 1]);
        let after_ok = end == bytes.len() || boundary(bytes[end]);
        if before_ok && after_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// IDF-weighted query coverage: how much of the query the top results
/// actually explain (ownmem's coverage signal, adapted to code search).
///
/// A confidence score answers "how sure is the ranker about this result";
/// coverage answers a different question — "how much of the question do
/// these results account for". A one-token symbol query has span coverage
/// 0 or 1 with nothing between, so tokens are weighted by IDF: covering a
/// rare term matters more than covering a common one. Coverage is computed
/// against the top `depth` results' content and file paths (lowercased
/// substring match, same semantics as `find_match_lines`).
///
/// Returns None when the query has no scorable tokens (pure CJK prose
/// tokenizes to bigrams that rarely appear verbatim; stopword-only queries
/// carry no signal) — absence means "not measurable", never "low".
pub fn query_coverage(
    query: &str,
    results: &[SearchResult],
    bm25_index: &Bm25Index,
    depth: usize,
) -> Option<f64> {
    const STOPWORDS: &[&str] = &[
        "how", "is", "the", "a", "an", "and", "or", "of", "in", "on", "to",
        "for", "with", "what", "where", "which", "who", "why", "are", "was",
        "does", "do", "did", "can", "could", "should", "would", "this",
        "that", "these", "those", "it", "its", "by", "from", "as", "at",
        "be", "been", "being", "has", "have", "had", "not", "but", "all",
    ];
    // Tokenize with the shared splitter (handles punctuation, camelCase,
    // snake_case — whitespace splitting left "error, handling" and
    // "error.handling" with inconsistent shapes), dedupe so a repeated query
    // word cannot double its weight, and drop stopwords/short tokens.
    // Deliberately NOT tokenize_query: the alias expansion is a translation
    // of the query, and coverage measures what the asker actually said.
    let mut tokens: Vec<String> = crate::tokens::tokenize(query)
        .into_iter()
        .filter(|t| t.len() >= 3 && !STOPWORDS.contains(&t.as_str()))
        .collect();
    tokens.sort();
    tokens.dedup();
    if tokens.is_empty() {
        return None;
    }
    // IDF weights from the live index vocabulary; unseen tokens (typos,
    // concepts the corpus never mentions) get the max weight — they are
    // exactly the evidence a wrong answer cannot cover.
    let idf = |token: &str| -> f64 {
        bm25_index
            .idf_of(token)
            .unwrap_or_else(|| bm25_index.max_idf().unwrap_or(1.0))
    };
    let total: f64 = tokens.iter().map(|t| idf(t)).sum();
    if total <= 0.0 {
        return None;
    }
    let window: Vec<&SearchResult> = results.iter().take(depth.max(1)).collect();
    let covered: f64 = tokens
        .iter()
        .filter(|token| {
            window.iter().any(|r| {
                // Word-boundary containment, not substring: "auth" must not
                // count as covering "author". ASCII tokens against
                // lowercased content, boundary = non-alphanumeric on both
                // sides (identifier-adjacent punctuation counts as a
                // boundary, so `retry_count` covers "retry" but not
                // "retries" — stemming is deliberately out of scope).
                word_contains(&r.chunk.content, token)
                    || word_contains(&r.chunk.file_path, token)
            })
        })
        .map(|t| idf(t))
        .sum();
    // Rust's empty-iterator f64 sum() yields -0.0 (the additive identity of
    // IEEE addition), which formats as "-0%" — clamp to a clean zero.
    Some((covered / total).max(0.0))
}

/// Sentence-level facet split of a multi-part query, ported from OCE's
/// heuristic query planner (Python `domain/services/query_planner.py`).
///
/// The full query always stays first with full weight; each explicit
/// sentence/sub-clause is appended as an additional facet query so a later
/// fusion pass can vote across angles. Concept queries written as
/// "proxy shipping summary / catalogNo / previous issue" currently pool a
/// mean-pooled vector of unrelated tokens; the `catalogNo` facet alone hits
/// BM25 exactly and reaches the mapper XML the pooled query never recalls.
///
/// Split boundaries (kept conservative to avoid shredding code syntax):
/// newlines, `;`/`；`/`。`/`！`/`？`, ` | ` or ` / ` (space-padded pipes and
/// slashes — bare `/` stays untouched so URLs and paths survive), and `.`
/// followed by whitespace/end (mirrors OCE's lookbehind-free rule). Facets
/// shorter than [`FACET_MIN_CHARS`] are dropped (they carry no standalone
/// intent), capped at [`FACET_MAX_QUERIES`]. `SEMBLE_FACETS=off` disables.
///
/// Returns `[query]` when nothing splits — callers treat len<=1 as "no
/// facet pass" so single-clause queries keep byte-identical behaviour.
const FACET_MIN_CHARS: usize = 8;
const FACET_MAX_QUERIES: usize = 4;

pub fn split_query_facets(query: &str) -> Vec<String> {
    if std::env::var("SEMBLE_FACETS").ok().as_deref() == Some("off") {
        return vec![query.to_string()];
    }
    if query.chars().count() <= FACET_MIN_CHARS {
        return vec![query.to_string()];
    }
    // Char-index boundaries so CJK punctuation survives the split.
    let chars: Vec<char> = query.chars().collect();
    let is_boundary_at = |i: usize| -> bool {
        match chars[i] {
            '\n' | ';' | '；' | '。' | '！' | '？' => true,
            '|' | '/' => {
                // Space-padded only: `a | b` splits, `a/b` and `a|b` do not.
                i > 0
                    && chars[i - 1] == ' '
                    && i + 1 < chars.len()
                    && chars[i + 1] == ' '
            }
            '.' => {
                // `.` at end or followed by whitespace; a dot glued to text
                // (method call, version number, URL) never splits.
                i + 1 == chars.len() || chars[i + 1] == ' ' || chars[i + 1] == '\n'
            }
            '，' | '、' => true,
            _ => false,
        }
    };
    let mut facets: Vec<String> = Vec::new();
    let mut start = 0usize;
    for i in 0..chars.len() {
        if is_boundary_at(i) {
            push_facet(&mut facets, &chars[start..i]);
            start = i + 1;
        }
    }
    push_facet(&mut facets, &chars[start..]);
    // Dedupe case-insensitively; drop facets equal to the full query (OCE
    // parity: the full query already runs first, a duplicate vote would
    // double-count it).
    let full = query.trim().to_lowercase();
    facets.retain(|f| f.trim().to_lowercase() != full);
    facets.truncate(FACET_MAX_QUERIES - 1);
    let mut all = vec![query.to_string()];
    all.extend(facets);
    all
}

fn push_facet(out: &mut Vec<String>, chars: &[char]) {
    let facet: String = chars.iter().collect();
    let trimmed = facet.trim();
    if trimmed.chars().count() >= FACET_MIN_CHARS {
        out.push(trimmed.to_string());
    }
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

    fn coverage_chunk(content: &str, path: &str) -> SearchResult {
        SearchResult {
            chunk: Chunk::new(content.to_string(), path.to_string(), 1, 5, None),
            score: 1.0,
            match_lines: vec![],
            channels: None,
            expansion: false,
        }
    }

    #[test]
    fn coverage_full_when_results_explain_the_query() {
        let bm25 = crate::bm25::Bm25Index::build_streaming(2, |i| {
            match i {
                0 => vec!["retry".to_string(), "backoff".to_string(), "error".to_string()],
                _ => vec!["cache".to_string(), "error".to_string()],
            }
        });
        let results = vec![coverage_chunk(
            "fn retry_with_backoff() { let error = ...; }",
            "src/retry.rs",
        )];
        let cov = query_coverage("retry backoff", &results, &bm25, 3).unwrap();
        assert!(cov > 0.99, "both tokens covered: {cov}");
    }

    #[test]
    fn coverage_partial_when_one_token_uncovered() {
        let bm25 = crate::bm25::Bm25Index::build_streaming(2, |i| {
            match i {
                0 => vec!["retry".to_string(), "error".to_string()],
                _ => vec!["cache".to_string()],
            }
        });
        // "backoff" never appears in the corpus -> max IDF, uncovered.
        let results = vec![coverage_chunk("fn retry() { ... }", "src/retry.rs")];
        let cov = query_coverage("retry backoff", &results, &bm25, 3).unwrap();
        assert!(cov < 0.9, "uncovered rare token must dominate: {cov}");
        assert!(cov > 0.0);
    }

    #[test]
    fn coverage_none_for_stopword_only_queries() {
        let bm25 = crate::bm25::Bm25Index::build_streaming(1, |_| vec!["code".to_string()]);
        let results = vec![coverage_chunk("fn f() {}", "a.rs")];
        assert!(query_coverage("how is the a", &results, &bm25, 3).is_none());
    }

    #[test]
    fn coverage_counts_file_path_hits() {
        let bm25 = crate::bm25::Bm25Index::build_streaming(1, |_| {
            vec!["handler".to_string(), "auth".to_string()]
        });
        // "auth" only appears in the path, not the content.
        let results = vec![coverage_chunk("fn handle() {}", "src/auth_handler.rs")];
        let cov = query_coverage("auth handler", &results, &bm25, 3).unwrap();
        assert!(cov > 0.99, "path hits count: {cov}");
    }

    #[test]
    fn bm25_zero_hit_boundary_cases() {
        let tokens = vec!["quantum".to_string(), "flux".to_string()];
        let mut scores: HashMap<usize, f64> = HashMap::new();
        let vector_only = SearchResult {
            chunk: Chunk::new("x".into(), "a.rs".into(), 1, 1, None),
            score: 1.0,
            match_lines: vec![],
            channels: Some("vector".to_string()),
            expansion: false,
        };
        let fts_hit = SearchResult {
            channels: Some("fts".to_string()),
            ..vector_only.clone()
        };
        // Zero-hit + vector-only results → abstain.
        assert!(bm25_zero_hit_abstains(&[vector_only.clone()], &tokens, &scores));
        // BM25 hit (alias expansion added corpus tokens) → no abstain.
        scores.insert(0, 1.0);
        assert!(!bm25_zero_hit_abstains(&[vector_only], &tokens, &scores));
        // Zero-hit but an fts result present (docs-scope hit) → no abstain.
        let mut empty: HashMap<usize, f64> = HashMap::new();
        assert!(!bm25_zero_hit_abstains(&[fts_hit], &tokens, &empty));
        // Empty tokens (stopword-only query) with vector results → abstain.
        assert!(bm25_zero_hit_abstains(&[SearchResult {
            chunk: Chunk::new("x".into(), "a.rs".into(), 1, 1, None),
            score: 1.0,
            match_lines: vec![],
            channels: None,
            expansion: false,
        }], &[], &empty));
    }

    #[test]
    fn coverage_dedupes_repeated_query_tokens() {
        let bm25 = crate::bm25::Bm25Index::build_streaming(1, |_| {
            vec!["retry".to_string(), "backoff".to_string()]
        });
        let results = vec![coverage_chunk(
            "fn retry_with_backoff() {}",
            "src/retry.rs",
        )];
        // "retry retry backoff" — the repeated token must not double-count.
        let cov = query_coverage("retry retry backoff", &results, &bm25, 3).unwrap();
        assert!(cov > 0.99, "deduped tokens all covered: {cov}");
    }

    #[test]
    fn coverage_word_boundary_not_substring() {
        let bm25 = crate::bm25::Bm25Index::build_streaming(1, |_| {
            vec!["author".to_string()]
        });
        // "auth" must NOT count as covering "author" (substring inflation).
        let results = vec![coverage_chunk("fn author() {}", "src/author.rs")];
        let cov = query_coverage("auth", &results, &bm25, 3).unwrap();
        assert!(cov < 0.01, "substring must not count as coverage: {cov}");
        // But retry_count DOES cover "retry" (underscore is a boundary,
        // matching the shared tokenizer's identifier splitting).
        let bm25_2 = crate::bm25::Bm25Index::build_streaming(1, |_| {
            vec!["retry".to_string(), "count".to_string()]
        });
        let results_2 = vec![coverage_chunk("let retry_count = 3;", "a.rs")];
        let cov_2 = query_coverage("retry", &results_2, &bm25_2, 3).unwrap();
        assert!(cov_2 > 0.99, "identifier split covers the stem: {cov_2}");
    }

    #[test]
    fn coverage_tokenizes_punctuation_not_whitespace_only() {
        let bm25 = crate::bm25::Bm25Index::build_streaming(1, |_| {
            vec!["error".to_string(), "handling".to_string()]
        });
        // "error, handling" — punctuation-split, not glued.
        let results = vec![coverage_chunk("fn handle_error() {}", "src/error.rs")];
        let cov = query_coverage("error, handling", &results, &bm25, 3);
        // "handling" is not covered by handle_error (word boundary: handle
        // != handling), "error" is. Partial coverage, not None, not full.
        let cov = cov.unwrap();
        assert!(cov > 0.0 && cov < 1.0, "partial: {cov}");
    }

    #[test]
    fn facets_split_on_padded_slash_and_semicolons() {
        // The measured failure shape: multi-clause concept queries with
        // slash-separated facets. Space-padded slashes split; bare slashes
        // (paths, URLs) must not.
        assert_eq!(
            split_query_facets("proxy shipping summary / catalogNo / previous issue"),
            vec![
                "proxy shipping summary / catalogNo / previous issue",
                "proxy shipping summary",
                "catalogNo",
                "previous issue",
            ]
        );
    }

    #[test]
    fn facets_keep_code_syntax_intact() {
        // Method calls, version strings and URLs have no space-padded
        // boundaries, so a code-heavy query stays a single facet.
        assert_eq!(
            split_query_facets("foo.bar(v1.2.3) https://a.b/c"),
            vec!["foo.bar(v1.2.3) https://a.b/c"]
        );
    }

    #[test]
    fn facets_drop_tiny_clauses_and_cap_count() {
        // Clauses under FACET_MIN_CHARS carry no standalone intent and are
        // dropped; hard cap keeps the fan-out bounded.
        let got = split_query_facets("a; b; search order detail page; x; y; z");
        assert_eq!(got[0], "a; b; search order detail page; x; y; z");
        assert!(got.iter().skip(1).all(|f| f.len() >= FACET_MIN_CHARS));
        assert!(got.len() <= FACET_MAX_QUERIES);
    }

    #[test]
    fn facets_single_clause_returns_query_only() {
        assert_eq!(split_query_facets("where is the proxy send logic"),
                   vec!["where is the proxy send logic"]);
    }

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
            expansion: false,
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
    fn line_budget_degrades_oversized_and_backfills() {
        let results = vec![
            budget_chunk(1, 100),  // 100 行，装得下（剩 60）
            budget_chunk(200, 500), // 301 行，超剩余预算 → 降级为单行 stub（剩 59）
            budget_chunk(600, 650), // 51 行，装得下剩余 → 完整保留
        ];
        let kept = fit_results_to_line_budget(results, 160);
        // 完整保留装得下的；装不下的降级保留（pi-fovea warm tier），不再丢弃。
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[0].chunk.start_line, 1);
        assert_eq!(kept[0].chunk.content, "x");
        // 超预算条目：内容替换为 elided stub，match_lines 清空，占 1 行预算。
        assert!(kept[1].chunk.content.contains("(elided 200-500"));
        assert!(kept[1].match_lines.is_empty());
        // stub 只占 1 行预算，后续 51 行的结果仍装得下。
        assert_eq!(kept[2].chunk.content, "x");
    }

    #[test]
    fn line_budget_stops_when_even_stubs_do_not_fit() {
        // 预算耗尽后停止：stub 也占预算，无界尾部会破坏 budget 契约。
        let results = vec![
            budget_chunk(1, 10),   // 10 行，装得下（剩 2）
            budget_chunk(50, 400), // 351 行 → stub（剩 1）
            budget_chunk(500, 600), // 101 行 → stub（剩 0）
            budget_chunk(700, 800), // 预算 0 → 停止，丢弃
        ];
        let kept = fit_results_to_line_budget(results, 12);
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[0].chunk.content, "x");
        assert!(kept[1].chunk.content.contains("(elided 50-400"));
        assert!(kept[2].chunk.content.contains("(elided 500-600"));
    }

    #[test]
    fn line_budget_zero_is_noop_and_order_preserved() {
        let results = vec![budget_chunk(5, 10), budget_chunk(1, 3)];
        let kept = fit_results_to_line_budget(results.clone(), 0);
        assert_eq!(kept.len(), 2);
        // budget=0 是"无预算"直通，不是"零行"。
        assert_eq!(kept[0].chunk.content, "x");
        let kept = fit_results_to_line_budget(results, 4);
        // 6 行的首位装不下 → 降级 stub（占 1 行，剩 3）；3 行的次位装得下 → 完整。
        // rank 序保持：首位仍是首位。
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].chunk.start_line, 5);
        assert!(kept[0].chunk.content.contains("(elided 5-10"));
        assert_eq!(kept[1].chunk.content, "x");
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

// ============================================================================
// Context curation (BCE-inspired post-ranking pass, all offline): the fused
// ranking is post-processed so the final result set reads well and stays
// deduplicated — byte-identical and near-identical copies collapse, adjacent
// spans of one file merge, tiny spans get padded, exploratory queries get a
// skeletonized wide rendering, and one-hop structural expansion plus
// related-symbol hints complete the call chain around the picks.
// ============================================================================

/// Seats for near-identical copies sharing a basename (per-module pom.xml /
/// CI templates differing by a line or two): the semantic path scores every
/// copy alike and the list fills with one file under varying paths. Same-name
/// files with genuinely different content (index.ts, mod.rs) are untouched.
const DUP_BASENAME_CAP: usize = 2;
/// Line-set overlap above which same-basename candidates count as copied
/// variants (BCE dupLineJaccardMin).
const DUP_LINE_JACCARD_MIN: f64 = 0.7;
/// Extra candidates pulled into the rerank pool so dedup removals backfill
/// from the next-best survivors instead of shrinking the result set.
const DEDUP_POOL_EXTRA: usize = 8;

fn line_set(content: &str) -> HashSet<String> {
    content
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(String::from)
        .collect()
}

fn line_jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count();
    inter as f64 / (a.len() + b.len() - inter) as f64
}

fn content_fingerprint(content: &str) -> (usize, u64) {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    content.hash(&mut hasher);
    (content.len(), hasher.finish())
}

/// Rank-order dedup over the final result list. Byte-identical chunks at
/// different paths (copy-pasted module configs, vendored duplicates) never
/// earn a second seat — repeating picked content is pure waste. A
/// same-basename candidate is capped at [`DUP_BASENAME_CAP`] seats when its
/// line set largely overlaps chunks already seated under that name.
/// `SEMBLE_DEDUP=off` disables.
pub(crate) fn dedup_near_duplicates(results: Vec<SearchResult>) -> Vec<SearchResult> {
    if std::env::var("SEMBLE_DEDUP").ok().as_deref() == Some("off") || results.len() <= 1 {
        return results;
    }
    let mut kept: Vec<SearchResult> = Vec::with_capacity(results.len());
    let mut seen_content: HashSet<(usize, u64)> = HashSet::new();
    let mut seated_by_base: Vec<(String, HashSet<String>)> = Vec::new();
    for result in results {
        let fp = &result.chunk.file_path;
        let fingerprint = content_fingerprint(&result.chunk.content);
        if seen_content.contains(&fingerprint) {
            continue;
        }
        let base = fp
            .rsplit('/')
            .next()
            .unwrap_or(fp)
            .to_ascii_lowercase();
        let lines = line_set(&result.chunk.content);
        let near_copies = seated_by_base
            .iter()
            .filter(|(seated_base, seated_lines)| {
                *seated_base == base && line_jaccard(&lines, seated_lines) >= DUP_LINE_JACCARD_MIN
            })
            .count();
        if near_copies >= DUP_BASENAME_CAP {
            continue;
        }
        seen_content.insert(fingerprint);
        seated_by_base.push((base, lines));
        kept.push(result);
    }
    kept
}

/// Selected chunks of one file this close (in lines) merge into one span;
/// spans shorter than [`PAD_MIN_LINES`] get context padding on both sides
/// (BCE mergeGapLines / expandMinLines / expandPadLines).
const MERGE_GAP_LINES: usize = 2;
const PAD_MIN_LINES: usize = 6;
const PAD_LINES: usize = 3;

fn union_channels(a: Option<&str>, b: Option<&str>) -> Option<String> {
    match (a, b) {
        (None, None) => None,
        (None, Some(c)) | (Some(c), None) => Some(c.to_string()),
        (Some(a), Some(b)) if a == b => Some(a.to_string()),
        (Some(_), Some(_)) => Some("fts+vector".to_string()),
    }
}

/// Merge and pad spans using on-demand file lines. `file_lines` returns the
/// file's lines (CR stripped); `None` means the file is unreadable and its
/// results pass through untouched — line numbers must never lie, so no
/// merge/pad happens on content we cannot re-slice from the real file.
pub(crate) fn merge_and_pad_spans<F>(results: Vec<SearchResult>, file_lines: F) -> Vec<SearchResult>
where
    F: Fn(&str) -> Option<Vec<String>>,
{
    if results.is_empty()
        || std::env::var("SEMBLE_MERGE").ok().as_deref() == Some("off")
    {
        return results;
    }
    let mut by_file: HashMap<&str, Vec<usize>> = HashMap::new();
    for (rank, result) in results.iter().enumerate() {
        by_file
            .entry(result.chunk.file_path.as_str())
            .or_default()
            .push(rank);
    }
    // Merge chains per file in start-line order; groups keep their best rank
    // for output ordering.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for mut ranks in by_file.into_values() {
        ranks.sort_unstable_by_key(|&rank| (results[rank].chunk.start_line, rank));
        let mut current: Vec<usize> = vec![ranks[0]];
        for &rank in &ranks[1..] {
            let last = *current.last().expect("non-empty");
            let overlaps_or_close = results[rank].chunk.start_line
                <= results[last].chunk.end_line.saturating_add(1 + MERGE_GAP_LINES);
            if overlaps_or_close {
                current.push(rank);
            } else {
                groups.push(std::mem::take(&mut current));
                current = vec![rank];
            }
        }
        groups.push(current);
    }
    groups.sort_unstable_by_key(|group| group.iter().copied().min().unwrap());

    let mut out: Vec<SearchResult> = Vec::with_capacity(results.len());
    for group in &groups {
        let best_rank = group.iter().copied().min().unwrap();
        let path = results[best_rank].chunk.file_path.clone();
        let lines = file_lines(&path);
        if lines.is_none() {
            for &rank in group {
                out.push(results[rank].clone());
            }
            continue;
        }
        let lines = lines.expect("checked Some above");
        let start = group
            .iter()
            .map(|&rank| results[rank].chunk.start_line)
            .min()
            .unwrap_or(1);
        let end = group
            .iter()
            .map(|&rank| results[rank].chunk.end_line)
            .max()
            .unwrap_or(1);
        // Pad a too-small merged span so it carries context on its own.
        let (padded_start, padded_end) = if end.saturating_sub(start) + 1 < PAD_MIN_LINES {
            (
                start.saturating_sub(PAD_LINES).max(1),
                (end + PAD_LINES).min(lines.len()),
            )
        } else {
            (start, end)
        };
        if padded_start == 0 || padded_end < padded_start || padded_end > lines.len() {
            // File shrank or shifted since indexing: keep the original spans
            // rather than emit line numbers the content does not honor.
            for &rank in group {
                out.push(results[rank].clone());
            }
            continue;
        }
        let content = lines[padded_start - 1..padded_end].join("\n");
        let mut merged = results[best_rank].clone();
        let mut symbols: Vec<String> = Vec::new();
        // The clone already carries best_rank's match lines; union the
        // members' lines by line number so overlap never doubles an entry.
        let mut seen_lines: HashSet<usize> =
            merged.match_lines.iter().map(|m| m.line).collect();
        for &rank in group {
            for s in &results[rank].chunk.symbols {
                if !symbols.contains(s) {
                    symbols.push(s.clone());
                }
            }
            for line in &results[rank].match_lines {
                if seen_lines.insert(line.line) {
                    merged.match_lines.push(line.clone());
                }
            }
            merged.channels = union_channels(
                merged.channels.as_deref(),
                results[rank].channels.as_deref(),
            );
            merged.expansion |= results[rank].expansion;
        }
        merged.chunk.start_line = padded_start;
        merged.chunk.end_line = padded_end;
        merged.chunk.content = content;
        merged.chunk.symbols = symbols;
        out.push(merged);
    }
    out
}

// --- Broad-mode skeletonization (BCE skeletonize) ---------------------------

/// Hits longer than this render as a skeleton in broad mode.
const SKELETON_MIN_LINES: usize = 28;
const SKELETON_HEAD_LINES: usize = 12;
const SKELETON_TERM_KEEPS: usize = 10;

/// Lowercased match terms for skeleton line selection: query words,
/// identifier subwords, and CJK bigrams so a Chinese query still lights up
/// the matching comment lines.
pub(crate) fn skeleton_terms(query: &str) -> Vec<String> {
    let mut terms: Vec<String> = Vec::new();
    let mut push = |term: &str| {
        let term = term.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
        if term.chars().count() < 2 {
            return;
        }
        let lowered = term.to_lowercase();
        if !terms.contains(&lowered) {
            terms.push(lowered);
        }
    };
    for word in query.split_whitespace() {
        push(word);
        for part in crate::tokens::split_identifier(word) {
            push(&part);
        }
    }
    for bigram in crate::tokens::cjk_bigrams_of(query) {
        push(&bigram);
    }
    terms
}

/// Compress a long excerpt: the head of the span plus lines mentioning query
/// terms survive; elided runs collapse into a marker citing the real line
/// range so the agent can follow up with a targeted file read. Short excerpts
/// and term-less calls pass through untouched.
pub(crate) fn skeletonize(path: &str, start_line: usize, content: &str, terms: &[String]) -> String {
    let lines: Vec<&str> = content.lines().collect();
    if lines.len() <= SKELETON_MIN_LINES || terms.is_empty() {
        return content.to_string();
    }
    let mut keep = vec![false; lines.len()];
    for slot in keep.iter_mut().take(SKELETON_HEAD_LINES) {
        *slot = true;
    }
    let mut kept = 0usize;
    for (i, line) in lines.iter().enumerate().skip(SKELETON_HEAD_LINES) {
        if kept >= SKELETON_TERM_KEEPS {
            break;
        }
        let hit = if line.is_ascii() {
            terms.iter().any(|t| {
                t.is_ascii() && ascii_ci_contains(line.as_bytes(), t.as_bytes())
            })
        } else {
            let lowered = line.to_lowercase();
            terms.iter().any(|t| lowered.contains(t.as_str()))
        };
        if hit {
            keep[i] = true;
            kept += 1;
        }
    }
    let mut out = String::with_capacity(content.len() / 2);
    let mut i = 0usize;
    while i < lines.len() {
        if keep[i] {
            out.push_str(lines[i]);
            out.push('\n');
            i += 1;
            continue;
        }
        let mut j = i;
        while j < lines.len() && !keep[j] {
            j += 1;
        }
        if j - i <= 2 {
            for line in &lines[i..j] {
                out.push_str(line);
                out.push('\n');
            }
        } else {
            out.push_str(&format!(
                "... ({} lines omitted, read {}:{}-{})\n",
                j - i,
                path,
                start_line + i,
                start_line + j - 1
            ));
        }
        i = j;
    }
    while out.ends_with('\n') {
        out.pop();
    }
    out
}

// --- Broad/focused regime + manifest prior (BCE broad.go) -------------------

/// Broad mode widens the result window to this multiple of the caller's
/// top-k, capped: coverage across files beats depth within one for
/// exploratory queries.
const BROAD_TOPK_MULT: usize = 2;
const BROAD_TOPK_CAP: usize = 24;
/// Absolute top-1 semantic cosine below which the head counts as weak: no
/// chunk directly answers the query. Potion-code cosine sits ~0.10-0.12 for
/// unrelated pairs vs 0.35+ for aligned names; 0.20 separates them. Only
/// consulted for non-symbol, non-CJK queries (those live on exact lexical
/// evidence the cosine bar knows nothing about).
const WEAK_HEAD_COSINE: f64 = 0.20;
/// Injected manifest candidates enter at this fraction of the current best
/// score — same shape as the artifact pass.
const MANIFEST_INJECT_FLOOR: f64 = 0.6;
const MANIFEST_INJECT_MAX: usize = 5;

/// Exploratory-query guess (BCE queryLooksBroad): a query with no
/// identifier-like token (camelCase, snake_case, dotted or slashed names)
/// is LIKELY broad. Paired with the weak-head check this decides the broad
/// regime; alone it only governs the manifest prior's first-pass reach.
fn looks_like_code_token(token: &str) -> bool {
    let token = token.trim_matches(|c: char| {
        matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | ',' | ';' | ':' | '!' | '?' | '"' | '\'' | '`' | '。' | '，' | '？' | '！' | '、')
    });
    if token.is_empty() {
        return false;
    }
    if token.contains(['_', '/', '\\']) {
        return true;
    }
    if let Some(i) = token.find('.') {
        if i > 0 && i < token.len() - 1 {
            let bytes = token.as_bytes();
            if bytes[i - 1].is_ascii_alphanumeric() && bytes[i + 1].is_ascii_alphanumeric() {
                return true;
            }
        }
    }
    if token.contains("()") {
        return true;
    }
    let mut chars = token.chars().peekable();
    let mut prev_lower = false;
    while let Some(c) = chars.next() {
        if c.is_uppercase() && prev_lower {
            return true;
        }
        prev_lower = c.is_lowercase();
    }
    false
}

fn query_looks_broad(query: &str) -> bool {
    !query.split_whitespace().any(looks_like_code_token)
}

/// Queries whose answer lives in manifests, runtime configs and entry-point
/// wiring rather than in business code. Bare "config/配置" is deliberately
/// absent: specific locator queries ("路由配置在哪", "router config") contain
/// them too, and the blanket manifest boost buried their actual answers
/// under pom.xml noise (BCE's measured lesson).
const STRUCTURAL_INTENT_TERMS: &[&str] = &[
    // zh
    "架构", "技术栈", "项目配置", "如何配置", "怎么配置", "配置管理", "部署", "通信",
    "微服务", "中间件", "注册中心", "网关", "构建", "打包", "环境变量", "整体风格",
    "样式风格",
    // en (substring match on the lowercased query)
    "architecture", "tech stack", "project config", "config management",
    "configuration structure", "dependenc", "deploy", "communicat", "microservice",
    "middleware", "registry", "gateway", "infra", "build system", "styling",
];

fn query_wants_structure(query: &str) -> bool {
    let lower = query.to_lowercase();
    STRUCTURAL_INTENT_TERMS.iter().any(|term| lower.contains(term))
        // OCE classifier parity: the shared intent classifier's Overview
        // verdict (architecture / mechanism / workflow wording) feeds the
        // same manifest-prior gate. Additive OR — the term table stays the
        // primary signal, the classifier catches the phrasings it misses
        // ("event handling", "state management", "dispatch").
        || crate::classifier::classify_query_intent(query) == crate::classifier::Intent::Overview
}

/// Ecosystem-convention file names that carry the architecture answer
/// (dependencies, wiring, styles) — not project-specific knowledge.
pub(crate) fn is_manifest_basename(base: &str) -> bool {
    let b = base.to_ascii_lowercase();
    const NAMES: &[&str] = &[
        "package.json", "package-lock.json", "go.mod", "go.sum", "cargo.toml", "cargo.lock",
        "pyproject.toml", "requirements.txt", "composer.json", "pom.xml", "build.gradle",
        "build.gradle.kts", "settings.gradle", "settings.gradle.kts", "gemfile", "mix.exs",
        "makefile", "justfile", "dockerfile", "docker-compose.yml", "compose.yaml",
        "compose.yml", "readme.md", "readme",
        "application.yml", "application.yaml", "application.properties", "bootstrap.yml",
        "bootstrap.yaml", "bootstrap.properties",
    ];
    if NAMES.contains(&b.as_str()) {
        return true;
    }
    // XxxApplication.java carries the framework wiring annotations that state
    // the architecture outright.
    if b.ends_with("application.java") {
        return true;
    }
    if crate::file_walker::is_config_shaped_basename(base) {
        return true;
    }
    // Global stylesheets: style questions are answered by them, not by
    // component-scoped styles.
    let stem_ext = b.rsplit_once('.');
    if let Some((stem, ext)) = stem_ext {
        if matches!(ext, "css" | "less" | "scss" | "sass" | "styl") {
            return matches!(
                stem,
                "main" | "global" | "app" | "index" | "style" | "styles" | "theme" | "variables"
            );
        }
    }
    false
}

fn basename_of(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Outcome of one hybrid search pass: the ranked results plus the set-level
/// signals the callers need to interpret them.
#[derive(Debug, Clone, Default)]
pub struct SearchOutcome {
    pub results: Vec<SearchResult>,
    /// Head matches are weak — the sought functionality may live in another
    /// repository. Only meaningful when `results` is non-empty.
    pub weak_match: bool,
    /// Exploratory-query regime ran: wider file coverage, skeletonized
    /// excerpts.
    pub broad: bool,
    /// The window the caller should emit after post-processing (merge may
    /// fuse spans; truncation happens after, so fused slots backfill from
    /// the pool instead of shrinking the window).
    pub emitted: usize,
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
    path_semantic: Option<&PathSemanticIndex>,
    projection: Option<&str>,
) -> SearchOutcome {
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
            return SearchOutcome {
                results: search_bm25(query, bm25_index, chunks, top_k, selector),
                weak_match: false,
                broad: false,
                emitted: top_k,
            };
        }
    };
    mark("encode_query");
    let semantic_results = semantic_index.query(&query_embedding, candidate_count, selector);
    mark("semantic_scan");
    let semantic_scores: HashMap<usize, f64> = semantic_results
        .iter()
        .map(|&(idx, dist)| (idx, (1.0 - dist) as f64))
        .collect();
    // Broad/focused regime (BCE two-pass, offline stand-in): a surface-broad
    // query (no identifier-like token) whose head match is also semantically
    // weak gets the exploratory rendering — wider window, skeletonized
    // excerpts, manifest prior. A strong head keeps the focused pipeline
    // regardless of surface shape, so "how is auth handled" over a repo that
    // clearly answers it stays focused.
    let weak_cosine = std::env::var("SEMBLE_WEAK_COSINE")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(WEAK_HEAD_COSINE);
    let top_cosine = semantic_scores.values().copied().fold(0.0_f64, f64::max);
    let weak_head = top_cosine < weak_cosine;
    let broad = std::env::var("SEMBLE_BROAD").ok().as_deref() != Some("off")
        && query_looks_broad(query)
        && weak_head;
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
    // L1 multi-query fusion: score reformulations through the same two
    // channels and add them as decaying bonuses ON TOP of the primary
    // z-scored map. Sources: keyword-tail / stopword-stripped variants
    // (SEMBLE_MULTIQUERY=on) and the mined CJK projection (always, when the
    // query produced one). Replacing the primary with rank votes (client-side
    // PoC style) lost magnitude information and measured -3.2pt in-process;
    // additive bonuses keep the primary intact while letting variants break
    // ties and surface misses. The projection previously ran as its own RRF
    // facet group instead — but facet votes key on chunk location, so a facet
    // ranking a different span of an already-ranked file split its vote
    // against the main query instead of reinforcing it (measured: tray.rs
    // #1 in the projection facet stayed #4 fused).
    let mut variants: Vec<String> = Vec::new();
    if std::env::var("SEMBLE_MULTIQUERY").ok().as_deref() == Some("on") {
        variants.extend(query_variants(query));
    }
    if let Some(proj) = projection {
        if !variants.iter().any(|v| v == proj) {
            variants.push(proj.to_string());
        }
    }
    if !variants.is_empty() {
        let mut variant_maps: Vec<HashMap<usize, f64>> = Vec::new();
        for variant in &variants {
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
    }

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
            // Scope discipline (see the path-recall filter above): the
            // restricted artifact pass builds its own mask and must
            // intersect it with the query scope's, or an excluded file
            // re-enters through its extension.
            let scope_mask = selector_to_mask(selector, chunks.len());
            let mut mask = vec![false; chunks.len()];
            for (idx, chunk) in chunks.iter().enumerate() {
                if exts.contains(&crate::ranking::penalties::path_extension(
                    chunk.file_path.as_str(),
                )) {
                    mask[idx] = scope_mask
                        .as_deref()
                        .is_none_or(|sm| sm[idx]);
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
            // Config-shaped basenames (*.config.*, tsconfig*, *.conf.*, known
            // manifests) ride the restricted pass regardless of extension —
            // vite.config.ts / tailwind.config.cjs are config files even
            // though .ts/.cjs are code extensions. `SEMBLE_CONFIG_SHAPE=off`
            // restores the extension-only matcher.
            let config_shape =
                std::env::var("SEMBLE_CONFIG_SHAPE").ok().as_deref() != Some("off");
            // Token specificity over the basename space: "cargo" appearing in
            // one file name anchors far harder than "config" wallpapered
            // across thirty. Inverse basename frequency weights every match.
            let mut tok_files: HashMap<String, usize> = HashMap::new();
            for path in file_chunk_map.keys() {
                let name = path.rsplit('/').next().unwrap_or(path);
                let stem = name.rsplit_once('.').map(|(b, _)| b).unwrap_or(name);
                let mut seen: _HashSet<String> = _HashSet::new();
                for tok in crate::tokens::split_identifier(stem) {
                    let t = tok.to_ascii_lowercase();
                    if seen.insert(t.clone()) {
                        *tok_files.entry(t).or_insert(0) += 1;
                    }
                }
            }
            let tok_weight = |tok: &str| -> f64 {
                let n = tok_files.get(tok).copied().unwrap_or(0);
                1.0 / (1.0 + n as f64)
            };
            let mut matches: Vec<(usize, f64)> = Vec::new();
            for (idx, chunk) in chunks.iter().enumerate() {
                let fp = chunk.file_path.as_str();
                let name = fp.rsplit('/').next().unwrap_or(fp);
                let ext_matched = exts.contains(&crate::ranking::penalties::path_extension(name));
                let shaped = config_shape && is_manifest_basename(name);
                if !ext_matched && !shaped {
                    continue;
                }
                let stem = name.rsplit_once('.').map(|(b, _)| b).unwrap_or(name);
                let mut score: f64 = crate::tokens::split_identifier(stem)
                    .into_iter()
                    .filter(|tok| qset.contains(&tok.to_ascii_lowercase()))
                    .map(|tok| tok_weight(&tok.to_ascii_lowercase()))
                    .sum();
                // Filename-as-anchor containment, config-shaped files only
                // ("config" ⊂ "tsconfig" | "appconfig"): compound config
                // names are the convention the exact-token matcher misses.
                // Kept off the extension-matched family, where containment
                // ("database" ⊂ "database_helper") mints noise matches.
                if score <= 0.0 && shaped {
                    let lower_stem = stem.to_ascii_lowercase();
                    score = qtokens
                        .iter()
                        .filter(|t| t.len() >= 4 && lower_stem.contains(t.as_str()))
                        .map(|t| tok_weight(t.as_str()))
                        .sum();
                }
                // Same meta-dir guard as the rerank exemption: .github/*.yml
                // sit inside the config alias family but are infrastructure,
                // not the answer, unless the query names the infrastructure.
                if score > 0.0 && (crate::ranking::penalties::meta_intent_query(query)
                    || !crate::ranking::penalties::is_meta_dir_path(fp))
                {
                    matches.push((idx, score));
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
                matches.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });
                let best_combined = combined.values().copied().fold(0.0_f64, f64::max);
                let max_score = matches[0].1.max(1e-9);
                for (idx, score) in matches.iter().take(5) {
                    // Strength-scaled floor: the file the query names most
                    // specifically enters highest; wallpaper-token matches
                    // trail instead of tying with it.
                    let floor = best_combined
                        * ARTIFACT_INTENT_INJECT_FLOOR
                        * (0.5 + 0.5 * (score / max_score));
                    let entry = combined.entry(*idx).or_insert(0.0);
                    if *entry < floor {
                        *entry = floor;
                    }
                }
            }
        }
    }

    // Manifest prior (BCE manifestBoost): architecture / stack / config
    // questions are answered by project manifests, tool configs and global
    // stylesheets, yet those files never resemble the query text on any
    // ranking path. When the query names that intent (or runs in broad
    // regime), inject the head chunks of well-known manifest basenames at a
    // floor of the current best score — same injection shape as the artifact
    // pass above. Symbol-anchored queries keep exact lexical ownership.
    if !is_symbol_query(query) && (broad || query_wants_structure(query)) && !file_chunk_map.is_empty()
    {
        let pooled_files: HashSet<&str> = combined
            .keys()
            .map(|&idx| chunks[idx].file_path.as_str())
            .collect();
        let best_combined = combined.values().copied().fold(0.0_f64, f64::max);
        let mut manifests: Vec<(&String, &Vec<usize>)> = file_chunk_map
            .iter()
            .filter(|(path, _)| {
                !pooled_files.contains(path.as_str())
                    && is_manifest_basename(basename_of(path))
            })
            .collect();
        // Deterministic order: two manifest files competing for the last slot
        // must not be decided by HashMap iteration order.
        manifests.sort_by(|a, b| a.0.cmp(b.0));
        let floor = best_combined * MANIFEST_INJECT_FLOOR;
        for (_, idxs) in manifests.into_iter().take(MANIFEST_INJECT_MAX) {
            // Head chunk: file-leading context (imports, package metadata) is
            // the stable answer to "which file".
            let Some(&pick) = idxs.first() else {
                continue;
            };
            if combined.contains_key(&pick) {
                continue;
            }
            combined.insert(pick, floor);
        }
    }

    // Path-recall backfill must run before the focused-view merge so the
    // injected chunks ride the same downstream boost/aggregate pipeline.
    // Two channels feed it: lexical path scores (query word vs path word,
    // best-normalized) and semantic path-document scores (query embedding vs
    // the per-file path doc, absolute-cosine pre-filtered then min-max). The
    // semantic channel catches synonym-shaped misses ("print form template"
    // vs ProxySendPrintForm.vue); the lexical channel keeps exact-name hits
    // authoritative. Either channel clearing its bar recalls the file.
    let path_recall_enabled = std::env::var("SEMBLE_PATH_RECALL").ok().as_deref() != Some("off");
    let sem_path_scores: HashMap<String, f64> = if path_recall_enabled
        && !is_symbol_query(query)
        && path_semantic
            .filter(|idx| !idx.paths.is_empty())
            .is_some()
    {
        let idx = path_semantic.expect("checked Some above");
        let min_cos = std::env::var("SEMBLE_PATH_SEM_MIN_COS")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(PATH_SEM_MIN_COSINE);
        let raw = idx.scores_raw(&query_embedding);
        let kept: Vec<(&String, f64)> = raw
            .iter()
            .filter(|(_, s)| **s >= min_cos)
            .map(|(p, s)| (p, *s))
            .collect();
        if kept.is_empty() {
            HashMap::new()
        } else {
            let (worst, best) = kept
                .iter()
                .fold((f64::MAX, f64::MIN), |(mn, mx), (_, s)| {
                    (mn.min(*s), mx.max(*s))
                });
            let span = (best - worst).max(1e-9);
            kept
                .iter()
                .map(|(p, s)| ((*p).clone(), ((s - worst) / span).clamp(0.0, 1.0)))
                .collect()
        }
    } else {
        HashMap::new()
    };
    if path_recall_enabled && !is_symbol_query(query) && !file_chunk_map.is_empty() {
        let min_score = std::env::var("SEMBLE_PATH_RECALL_MIN")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(PATH_RECALL_MIN_SCORE);
        let floor_frac = std::env::var("SEMBLE_PATH_RECALL_FLOOR")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(PATH_RECALL_INJECT_FLOOR);
        let pooled_files: std::collections::HashSet<&str> = combined
            .keys()
            .map(|&idx| chunks[idx].file_path.as_str())
            .collect();
        let best_combined = combined.values().copied().fold(0.0_f64, f64::max);
        // Channel merge: max(lexical, semantic) per file.
        let mut recall: HashMap<&str, f64> = HashMap::new();
        let lex_scores = file_path_scores_with_stats(query, path_stats);
        for (path, score) in &lex_scores {
            *recall.entry(path.as_str()).or_insert(0.0) = *score;
        }
        for (path, score) in &sem_path_scores {
            let slot = recall.entry(path.as_str()).or_insert(0.0);
            if *score > *slot {
                *slot = *score;
            }
        }
        // Scope discipline: a query scope (globs/langs) must make excluded
        // files invisible to every channel. Path recall injects by file
        // path, bypassing the chunk-index selector the other channels honor
        // — filter its candidates against the selector's allowed paths
        // (measured: --glob '!auth.py' still injected auth.py via a 1.0
        // path score).
        let scoped_paths: Option<std::collections::HashSet<&str>> = selector.map(|allowed| {
            allowed
                .iter()
                .map(|&idx| chunks[idx].file_path.as_str())
                .collect()
        });
        let mut injects: Vec<(&str, f64)> = recall
            .iter()
            .filter(|(path, score)| {
                **score >= min_score
                    && !pooled_files.contains(*path)
                    && scoped_paths.as_ref().is_none_or(|ok| ok.contains(*path))
            })
            .map(|(p, s)| (*p, *s))
            .collect();
        // Strongest path match injects first.
        injects.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        if std::env::var_os("SEMBLE_DEBUG_ARTIFACT").is_some() {
            eprintln!(
                "[path-recall] lex={} sem={} candidates={} injecting={:?}",
                lex_scores.len(),
                sem_path_scores.len(),
                injects.len(),
                injects
                    .iter()
                    .take(3)
                    .map(|(p, s)| (*p, *s))
                    .collect::<Vec<_>>()
            );
        }
        for (path, score) in injects.into_iter().take(3) {
            let Some(idxs) = file_chunk_map.get(path) else {
                continue;
            };
            // Head chunk: file-leading context (imports, class header,
            // first statement) is the stable answer to "which file".
            let Some(&pick) = idxs.first() else {
                continue;
            };
            if combined.contains_key(&pick) {
                continue;
            }
            let floor = best_combined * floor_frac * score.max(0.5);
            combined.insert(pick, floor);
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
    boost_sibling_chunks(&mut combined, chunks, &ranking_query, selector);
    mark("boost_sibling");

    if let Some(g) = graph {
        boost_from_graph(&mut combined, chunks, file_chunk_map, g, selector);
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
            let sem_weight_override = std::env::var("SEMBLE_PATH_SEM_RERANK")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(PATH_SEM_WEIGHT);
            let sem_path_score = if sem_weight_override > 0.0 {
                sem_path_scores
                    .get(chunks[idx].file_path.as_str())
                    .copied()
                    .unwrap_or(0.0)
            } else {
                0.0
            };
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
                            + VERSION_VARIANT_PATH_WEIGHT * variant_score
                            + PATH_SEM_WEIGHT * sem_path_score),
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
    // Broad regime widens the emitted window: exploratory queries need
    // coverage across files, and the skeleton rendering below keeps each
    // hit's token footprint small.
    let top_k_eff = if broad {
        (top_k.saturating_mul(BROAD_TOPK_MULT))
            .min(BROAD_TOPK_CAP)
            .max(top_k)
    } else {
        top_k
    };
    // The rerank pool carries DEDUP_POOL_EXTRA extra candidates so the dedup
    // pass below backfills removals instead of shrinking the answer.
    // The rerank pool carries DEDUP_POOL_EXTRA extra candidates so the dedup
    // pass below backfills removals instead of shrinking the answer; with
    // dedup disabled the historical pool size stands.
    let dedup_on = std::env::var("SEMBLE_DEDUP").ok().as_deref() != Some("off");
    let rerank_pool = if dedup_on {
        top_k_eff.max(pool_floor).saturating_add(DEDUP_POOL_EXTRA)
    } else {
        top_k_eff.max(pool_floor)
    };
    let ranked = rerank_topk(
        &combined,
        chunks,
        rerank_pool,
        alpha_weight < 1.0,
        query,
        broad || query_wants_structure(query),
    );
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
                expansion: false,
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
    results = dedup_near_duplicates(results);
    // Return the pool, not the final window: the caller merges same-file
    // spans first (fusing frees slots) and truncates to `emitted` afterwards,
    // so the window always stays full of the next-best ranked entries.
    let pool_extra = if dedup_on { DEDUP_POOL_EXTRA } else { 0 };
    results.truncate(top_k_eff.max(1).saturating_add(pool_extra));
    if broad {
        // Broad answers are candidate lists, not deep dives: long excerpts
        // shrink to skeletons (head + term-matching lines, elided runs cite
        // their line range) so the token budget spreads across many files.
        let terms = skeleton_terms(query);
        for result in &mut results {
            result.chunk.content = skeletonize(
                &result.chunk.file_path,
                result.chunk.start_line,
                &result.chunk.content,
                &terms,
            );
        }
    }
    // A semantically weak head means the query likely has no real answer in
    // this codebase — surface that instead of letting weak matches imply the
    // implementation was found. Symbol queries live on exact lexical evidence
    // and CJK queries on an unreliable-for-cosine channel; both are exempt.
    //
    // Second abstention signal (measured): BM25 zero-hit. When none of the
    // query's tokens exists in the corpus vocabulary, every result comes
    // from the vector channel alone — the question names something this
    // repository does not contain ('quantum flux capacitor' on a Rust code
    // search tool). The static embedder's absolute cosine is uncalibrated
    // (measured: unrelated 0.2997 vs related 0.3447 — the 0.20 threshold
    // never fires), but BM25's zero-hit is a hard lexical fact. Ablated
    // queries keep fts+vector (their terms live in other files), so this
    // does not fire when the answer merely moved.
    let weak_match = !results.is_empty()
        && !is_symbol_query(query)
        && !crate::tokens::contains_cjk_or_hangul(query)
        && (weak_head || bm25_zero_hit_abstains(&results, &tokens, &bm25_scores));
    SearchOutcome {
        results,
        weak_match,
        broad,
        emitted: top_k_eff,
    }
}

// --- One-hop structural expansion + related-symbol hints (BCE relate.go) ----

/// Referenced definitions pulled into the result tail.
const EXPANSION_MAX_REFS: usize = 4;
/// Cross-file callers appended, one per file.
const EXPANSION_MAX_CALLERS: usize = 3;
/// Implementations of referenced types (bases bridge).
const EXPANSION_MAX_IMPLS: usize = 2;
/// Symbols shorter than this are too generic to seed expansion.
const EXPANSION_MIN_SEED_LEN: usize = 4;
/// A symbol invoked from more files than this is infrastructure-grade
/// generic (a shared HTTP wrapper, a base response type) — pulling its
/// definition into every search is repetitive noise.
const EXPANSION_FANOUT_MAX: usize = 15;
/// Head picks whose symbols seed the caller direction.
const EXPANSION_SEED_LIMIT: usize = 6;

/// Identifier-shaped tokens (≥3 chars, not starting with a digit) extracted
/// from source text. Matching is exact against known symbol names, so
/// language keywords are harmless.
fn ident_tokens(content: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let bytes = content.as_bytes();
    let mut start: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate() {
        let is_ident = b == b'_' || b.is_ascii_alphanumeric();
        if is_ident {
            if start.is_none() {
                start = Some(i);
            }
            continue;
        }
        if let Some(s) = start.take() {
            if i - s >= 3 && !bytes[s].is_ascii_digit() {
                out.insert(content[s..i].to_string());
            }
        }
    }
    if let Some(s) = start {
        if bytes.len() - s >= 3 && !bytes[s].is_ascii_digit() {
            out.insert(content[s..].to_string());
        }
    }
    out
}

/// One-hop structural expansion appended after the ranked picks. Retrieval
/// ranks chunks by query relevance, so definitions the picks depend on and
/// sibling symbols on the same flow score poorly and get dropped. This pass
/// closes the gap structurally instead of semantically, using the structured
/// `symbols` / `calls` / `bases` fields the AST chunker already produced:
///
/// 1. referenced definitions: symbols the picks invoke that the corpus
///    defines elsewhere — smallest defining chunk wins per symbol;
/// 2. bases bridge: chunks implementing a referenced type (`bases` names it);
/// 3. cross-file callers: chunks invoking the picks' own symbols, one per
///    file, spread across layers.
///
/// Expansions are flagged `expansion` and appended at the tail where budget
/// consumers can drop them freely. `SEMBLE_RELEX=off` disables.
pub(crate) fn expand_relations(
    results: &mut Vec<SearchResult>,
    chunks: &[Chunk],
    selector: Option<&[usize]>,
) {
    if std::env::var("SEMBLE_RELEX").ok().as_deref() == Some("off")
        || results.is_empty()
        || chunks.is_empty()
    {
        return;
    }
    // Scope discipline: expansion pulls one-hop relations into the tail; a
    // scope-excluded file must not re-enter through a call/reference edge
    // (measured: --glob '!auth.py' re-entered via expansion chunks).
    let in_scope = |idx: usize| selector.is_none_or(|s| s.contains(&idx));
    // Symbol → smallest defining chunk (deterministic tie: lowest index).
    let mut defs: HashMap<&str, (usize, usize)> = HashMap::new(); // sym -> (chunk idx, span)
    for (i, chunk) in chunks.iter().enumerate() {
        let span = chunk.end_line.saturating_sub(chunk.start_line) + 1;
        for sym in &chunk.symbols {
            if sym.len() < 3 {
                continue;
            }
            match defs.get(sym.as_str()) {
                Some(&(_, prev_span)) if prev_span <= span => {}
                _ => {
                    defs.insert(sym.as_str(), (i, span));
                }
            }
        }
    }
    // File fanout over the corpus call graph: how many distinct files invoke
    // a symbol. Memoization is unnecessary — one pass builds every count.
    let mut fanout: HashMap<&str, HashSet<&str>> = HashMap::new();
    for chunk in chunks {
        for call in &chunk.calls {
            fanout
                .entry(call.as_str())
                .or_default()
                .insert(chunk.file_path.as_str());
        }
    }
    let picked_locations: HashSet<String> = results
        .iter()
        .map(|r| r.chunk.location())
        .collect();
    let picked_symbols: HashSet<&str> = results
        .iter()
        .flat_map(|r| r.chunk.symbols.iter().map(String::as_str))
        .collect();
    let tail_score = results
        .iter()
        .map(|r| r.score)
        .fold(f64::MAX, f64::min)
        * 0.5;

    // (1) Referenced definitions. Frequency across the picks' `calls` ranks
    // which dependencies the picked code actually leans on.
    let mut ref_counts: HashMap<&str, usize> = HashMap::new();
    for result in results.iter() {
        for call in &result.chunk.calls {
            if let Some((name, _)) = defs.get_key_value(call.as_str()) {
                if !picked_symbols.contains(name) {
                    *ref_counts.entry(*name).or_insert(0) += 1;
                }
            }
        }
    }
    let mut referenced: Vec<(&str, usize)> = ref_counts.into_iter().collect();
    referenced.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

    let mut added_locations: HashSet<String> = picked_locations;
    let mut push_expansion = |idx: usize,
                              added: &mut HashSet<String>,
                              out: &mut Vec<SearchResult>,
                              score: f64| {
        let location = chunks[idx].location();
        if added.contains(&location) || !in_scope(idx) {
            return false;
        }
        added.insert(location);
        out.push(SearchResult {
            chunk: chunks[idx].clone(),
            score,
            match_lines: Vec::new(),
            // `expansion: true` is the marker; channels stay None so the
            // field keeps its fts/vector vocabulary.
            channels: None,
            expansion: true,
        });
        true
    };

    let mut added_refs = 0usize;
    let mut bridge_names: HashSet<String> = HashSet::new();
    for (sym, _) in &referenced {
        if added_refs >= EXPANSION_MAX_REFS {
            break;
        }
        // Genericity gate: a definition referenced across half the codebase
        // is a utility every search would re-pull; the slot backfills with
        // the next, more specific symbol.
        if fanout.get(sym).is_some_and(|files| files.len() > EXPANSION_FANOUT_MAX) {
            continue;
        }
        let Some(&(idx, _)) = defs.get(*sym) else {
            continue;
        };
        if push_expansion(idx, &mut added_locations, results, tail_score) {
            added_refs += 1;
            bridge_names.insert((*sym).to_string());
        }
    }
    for sym in results.iter().flat_map(|r| r.chunk.calls.iter()) {
        if defs.contains_key(sym.as_str()) {
            bridge_names.insert(sym.clone());
        }
    }

    // (2) Bases bridge: layered codebases route calls through a trait or
    // abstract base, so the picks reference the interface while the logic
    // lives in an implementation chunk the picks never name.
    let mut impls: Vec<(usize, usize)> = Vec::new(); // (chunk idx, matches)
    for (i, chunk) in chunks.iter().enumerate() {
        if added_locations.contains(&chunk.location()) || chunk.bases.is_empty() {
            continue;
        }
        let matches = chunk
            .bases
            .iter()
            .filter(|base| {
                bridge_names.contains(base.as_str())
                    && fanout
                        .get(base.as_str())
                        .is_none_or(|files| files.len() <= EXPANSION_FANOUT_MAX)
            })
            .count();
        if matches > 0 {
            impls.push((i, matches));
        }
    }
    impls.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut added_impls = 0usize;
    for (idx, _) in impls {
        if added_impls >= EXPANSION_MAX_IMPLS {
            break;
        }
        if push_expansion(idx, &mut added_locations, results, tail_score) {
            added_impls += 1;
        }
    }

    // (3) Cross-file callers of the picks' own symbols. One caller per file
    // keeps the expansion spread across layers instead of piling onto one;
    // generic seeds (fanout over the cap) are skipped outright.
    let mut seeds: Vec<String> = Vec::new();
    'seeds: for result in results.iter().take(EXPANSION_SEED_LIMIT) {
        for sym in &result.chunk.symbols {
            if sym.len() < EXPANSION_MIN_SEED_LEN
                || fanout
                    .get(sym.as_str())
                    .is_some_and(|files| files.len() > EXPANSION_FANOUT_MAX)
            {
                continue;
            }
            if !seeds.contains(sym) {
                seeds.push(sym.clone());
            }
            if seeds.len() >= EXPANSION_SEED_LIMIT {
                break 'seeds;
            }
        }
    }
    if seeds.is_empty() {
        return;
    }
    let covered_files: HashSet<String> = results
        .iter()
        .map(|r| r.chunk.file_path.clone())
        .collect();
    let mut callers: Vec<(usize, usize)> = Vec::new();
    for (i, chunk) in chunks.iter().enumerate() {
        if added_locations.contains(&chunk.location())
            || covered_files.contains(chunk.file_path.as_str())
        {
            continue;
        }
        let matches = chunk
            .calls
            .iter()
            .filter(|call| seeds.iter().any(|seed| seed.as_str() == call.as_str()))
            .count();
        if matches > 0 {
            callers.push((i, matches));
        }
    }
    callers.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut used_files: HashSet<String> = covered_files;
    let mut added_callers = 0usize;
    for (idx, _) in callers {
        if added_callers >= EXPANSION_MAX_CALLERS {
            break;
        }
        let file = chunks[idx].file_path.clone();
        if used_files.contains(&file) {
            continue;
        }
        used_files.insert(file);
        if push_expansion(idx, &mut added_locations, results, tail_score) {
            added_callers += 1;
        }
    }
}

/// Symbols the selected context references and the corpus defines, but whose
/// definitions did not make it into the output. Agents use these as grep
/// leads instead of guessing names (BCE relatedSymbolHints).
pub fn related_symbol_hints(
    results: &[SearchResult],
    chunks: &[Chunk],
) -> Vec<crate::types::RelatedSymbol> {
    const MAX_HINTS: usize = 8;
    /// Symbols defined in more chunks than this (constructors `new`,
    /// helpers `fixture`/`fmt`...) are vocabulary noise, not grep leads —
    /// a lead must point at a place worth visiting.
    const HINT_MAX_DEFS: usize = 4;
    if results.is_empty() || chunks.is_empty() {
        return Vec::new();
    }
    let shown_symbols: HashSet<&str> = results
        .iter()
        .flat_map(|r| r.chunk.symbols.iter().map(String::as_str))
        .collect();
    // First defining chunk per symbol with the declaration position inside
    // its `symbols` list, so hints carry a real jump-to line.
    let mut defs: HashMap<&str, (usize, usize)> = HashMap::new();
    let mut def_counts: HashMap<&str, usize> = HashMap::new();
    for (i, chunk) in chunks.iter().enumerate() {
        for (pos, sym) in chunk.symbols.iter().enumerate() {
            defs.entry(sym.as_str()).or_insert((i, pos));
            *def_counts.entry(sym.as_str()).or_insert(0) += 1;
        }
    }
    if defs.is_empty() {
        return Vec::new();
    }
    // Reference counts over the shown content; definitions already covered by
    // a shown span or shown symbol are excluded.
    let mut refs: HashMap<String, usize> = HashMap::new();
    for result in results {
        for tok in ident_tokens(&result.chunk.content) {
            if shown_symbols.contains(tok.as_str()) {
                continue;
            }
            if defs.contains_key(tok.as_str()) {
                *refs.entry(tok).or_insert(0) += 1;
            }
        }
    }
    let mut ranked: Vec<(String, usize)> = refs.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let shown_spans: HashMap<&str, Vec<(usize, usize)>> = {
        let mut m: HashMap<&str, Vec<(usize, usize)>> = HashMap::new();
        for r in results {
            m.entry(r.chunk.file_path.as_str())
                .or_default()
                .push((r.chunk.start_line, r.chunk.end_line));
        }
        m
    };
    let mut out = Vec::new();
    for (sym, _) in ranked {
        if out.len() >= MAX_HINTS {
            break;
        }
        // Genericity gate: a name declared all over the corpus (`new`,
        // `fmt`, per-module helpers) leads nowhere specific.
        if def_counts.get(sym.as_str()).copied().unwrap_or(0) > HINT_MAX_DEFS {
            continue;
        }
        let Some(&(idx, pos)) = defs.get(sym.as_str()) else {
            continue;
        };
        let def = &chunks[idx];
        // A definition whose span is already inside a shown excerpt is not a
        // lead — the agent has it.
        if shown_spans
            .get(def.file_path.as_str())
            .is_some_and(|spans| {
                spans.iter().any(|&(s, e)| {
                    def.start_line >= s && def.end_line <= e
                })
            })
        {
            continue;
        }
        out.push(crate::types::RelatedSymbol {
            name: sym.to_string(),
            path: def.file_path.clone(),
            line: def.symbol_lines.get(pos).copied().unwrap_or(def.start_line),
        });
    }
    out
}

#[cfg(test)]
mod curation_tests {
    use super::*;

    fn result(content: &str, path: &str, start: usize, end: usize) -> SearchResult {
        SearchResult {
            chunk: Chunk::new(content.into(), path.into(), start, end, None),
            score: 1.0,
            match_lines: vec![],
            channels: None,
            expansion: false,
        }
    }

    fn result_at<'a>(results: &'a [SearchResult], path: &str, start: usize) -> &'a SearchResult {
        results
            .iter()
            .find(|r| r.chunk.file_path == path && r.chunk.start_line == start)
            .unwrap_or_else(|| panic!("missing {path}:{start}"))
    }

    // --- near-duplicate dedup -------------------------------------------

    #[test]
    fn dedup_drops_byte_identical_content_at_different_paths() {
        let results = vec![
            result("same\nlines", "a/x.rs", 1, 2),
            result("same\nlines", "b/x.rs", 1, 2),
            result("different", "c/y.rs", 1, 1),
        ];
        let kept = dedup_near_duplicates(results);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].chunk.file_path, "a/x.rs");
        assert_eq!(kept[1].chunk.file_path, "c/y.rs");
    }

    #[test]
    fn dedup_caps_same_basename_near_copies_but_keeps_distinct_content() {
        let base = "l1\nl2\nl3\nl4\nl5\nl6\n";
        let variant = "l1\nl2\nl3\nl4\nl5\nl6 changed\n";
        let results = vec![
            result(base, "m1/pom.xml", 1, 7),
            result(variant, "m2/pom.xml", 1, 7),
            result("l1\nl2\nl3\nl4\nl5\nl6 other\n", "m3/pom.xml", 1, 7),
            // Same basename, genuinely different content: untouched.
            result("completely\ndifferent\nindex\nmodule\nfile\nhere\n", "m4/pom.xml", 1, 7),
        ];
        let kept = dedup_near_duplicates(results);
        assert_eq!(kept.len(), 3, "third near-copy must defer, distinct content stays");
        assert!(!kept.iter().any(|r| r.chunk.file_path == "m3/pom.xml"));
    }

    // --- adjacent-span merge + small-span padding ------------------------

    fn file_lines(lines: Vec<String>) -> impl Fn(&str) -> Option<Vec<String>> {
        move |_path| Some(lines.clone())
    }

    #[test]
    fn merge_joins_close_spans_and_reslices_from_file_lines() {
        let lines: Vec<String> = (1..=30)
            .map(|i| {
                if i == 6 {
                    "gap between chunks".to_string()
                } else {
                    format!("line {i}")
                }
            })
            .collect();
        let results = vec![
            result("line 2\nline 3\nline 4", "f.rs", 2, 4),
            result("line 6\nline 7", "f.rs", 6, 7),
            result("line 20\nline 21", "g.rs", 20, 21),
        ];
        let merged = merge_and_pad_spans(results, file_lines(lines));
        assert_eq!(merged.len(), 2, "close spans fuse, distant stay");
        let fused = result_at(&merged, "f.rs", 2);
        assert_eq!(fused.chunk.end_line, 7);
        assert!(fused.chunk.content.contains("gap between chunks"));
        assert!(fused.chunk.content.starts_with("line 2"));
        assert!(fused.chunk.content.ends_with("line 7"));
    }

    #[test]
    fn small_spans_get_context_padding() {
        let lines: Vec<String> = (1..=30).map(|i| format!("line {i}")).collect();
        let results = vec![result("line 10\nline 11\nline 12", "f.rs", 10, 12)];
        let merged = merge_and_pad_spans(results, file_lines(lines));
        let padded = &merged[0].chunk;
        assert_eq!(padded.start_line, 7);
        assert_eq!(padded.end_line, 15);
        assert!(padded.content.starts_with("line 7"));
        assert!(padded.content.ends_with("line 15"));
    }

    #[test]
    fn unreadable_files_keep_their_original_spans() {
        let results = vec![
            result("line 2\nline 3\nline 4", "f.rs", 2, 4),
            result("line 6\nline 7", "f.rs", 6, 7),
        ];
        let merged = merge_and_pad_spans(results, |_| None);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].chunk.start_line, 2);
        assert_eq!(merged[1].chunk.start_line, 6);
    }

    // --- skeletonization --------------------------------------------------

    #[test]
    fn skeletonize_keeps_head_term_lines_and_cites_omitted_ranges() {
        let mut content = String::new();
        for i in 1..=40 {
            content.push_str(&match i {
                15 => "let token = authToken();".to_string(),
                _ => format!("filler line {i}"),
            });
            content.push('\n');
        }
        let terms = skeleton_terms("check authToken expiry");
        let out = skeletonize("f.rs", 100, &content, &terms);
        assert!(out.contains("filler line 1"));
        assert!(out.contains("let token = authToken();"));
        assert!(!out.contains("filler line 30"));
        assert!(out.contains("... ("));
        // The 2-line gap between the head and the term line survives literally
        // (runs of <=2 lines are kept), so the single elided run is 16..40.
        assert!(out.contains("filler line 14"));
        assert!(out.contains("read f.rs:115-139"), "{out}");
    }

    #[test]
    fn skeletonize_passes_short_or_termless_content_through() {
        let short = "a\nb\n";
        assert_eq!(skeletonize("f.rs", 1, short, &["a".into()]), short);
        let long = "x\n".repeat(40);
        assert_eq!(skeletonize("f.rs", 1, &long, &[]), long);
    }

    #[test]
    fn skeleton_terms_include_cjk_bigrams_and_identifier_subwords() {
        let terms = skeleton_terms("校验 authToken");
        assert!(terms.contains(&"校验".to_string()));
        assert!(terms.iter().any(|t| t == "auth" || t == "token"));
    }

    // --- broad regime heuristics + manifest prior -------------------------

    #[test]
    fn broad_detection_by_surface_shape() {
        assert!(query_looks_broad("what is the overall architecture style"));
        assert!(query_looks_broad("整体架构是什么风格"));
        assert!(!query_looks_broad("how is loginWithEmail handled"));
        assert!(!query_looks_broad("where is user_repo defined"));
        assert!(!query_looks_broad("check tsconfig.json settings"));
    }

    #[test]
    fn structural_intent_matches_bilingual_terms() {
        assert!(query_wants_structure("项目技术栈是什么"));
        assert!(query_wants_structure("how do the microservices communicate"));
        assert!(!query_wants_structure("router config"), "bare config must not fire (BCE lesson)");
        assert!(!query_wants_structure("sort users by name"));
    }

    #[test]
    fn manifest_basenames_cover_ecosystem_conventions() {
        assert!(is_manifest_basename("package.json"));
        assert!(is_manifest_basename("Cargo.toml"));
        assert!(is_manifest_basename("UserApplication.java"));
        assert!(is_manifest_basename("application.yml"));
        assert!(is_manifest_basename("theme.scss"));
        assert!(is_manifest_basename("tsconfig.node.json"));
        assert!(!is_manifest_basename("main.rs"));
        assert!(!is_manifest_basename("button.css"), "component styles are not global");
    }

    // --- related-symbol hints ----------------------------------------------

    #[test]
    fn related_hints_list_referenced_but_unshown_definitions() {
        let mut def = Chunk::new("struct AuthError;".into(), "err.rs".into(), 4, 6, None);
        def.symbols = vec!["AuthError".into()];
        def.symbol_lines = vec![4];
        let shown_chunk = Chunk::new("handle AuthError here".into(), "main.rs".into(), 1, 2, None);
        let results = vec![SearchResult {
            chunk: shown_chunk,
            score: 1.0,
            match_lines: vec![],
            channels: None,
            expansion: false,
        }];
        let hints = related_symbol_hints(&results, &[def]);
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].name, "AuthError");
        assert_eq!(hints[0].path, "err.rs");
        assert_eq!(hints[0].line, 4);
    }

    #[test]
    fn related_hints_exclude_covered_definitions() {
        let mut def = Chunk::new("struct AuthError;".into(), "main.rs".into(), 1, 6, None);
        def.symbols = vec!["AuthError".into()];
        def.symbol_lines = vec![1];
        let results = vec![result("handle AuthError here", "main.rs", 1, 6)];
        assert!(related_symbol_hints(&results, &[def]).is_empty());
    }

    // --- one-hop structural expansion ---------------------------------------

    fn chunk_with(
        content: &str,
        path: &str,
        symbols: &[&str],
        calls: &[&str],
        bases: &[&str],
    ) -> Chunk {
        let mut c = Chunk::new(content.into(), path.into(), 1, 5, None);
        c.symbols = symbols.iter().map(|s| s.to_string()).collect();
        c.symbol_lines = symbols.iter().map(|_| 1).collect();
        c.calls = calls.iter().map(|s| s.to_string()).collect();
        c.bases = bases.iter().map(|s| s.to_string()).collect();
        c
    }

    fn expansion_paths(results: &[SearchResult]) -> Vec<String> {
        results
            .iter()
            .filter(|r| r.expansion)
            .map(|r| r.chunk.file_path.clone())
            .collect()
    }

    #[test]
    fn expansion_pulls_smallest_referenced_def_impl_and_caller() {
        let mut chunks = vec![
            chunk_with("use UserRepo;", "svc.rs", &["UserService"], &["UserRepo"], &[]),
            chunk_with("big def", "big_def.rs", &["UserRepo"], &[], &[]),
            chunk_with("small def", "small_def.rs", &["UserRepo"], &[], &[]),
            chunk_with("calls service", "caller.rs", &[], &["UserService"], &[]),
            chunk_with("impl UserRepo", "impl.rs", &["UserRepoImpl"], &[], &["UserRepo"]),
        ];
        // "Smallest defining chunk wins" only bites when spans differ.
        chunks[1].end_line = 60;
        let mut results = vec![SearchResult {
            chunk: chunks[0].clone(),
            score: 1.0,
            match_lines: vec![],
            channels: None,
            expansion: false,
        }];
        expand_relations(&mut results, &chunks, None);
        let expansions = expansion_paths(&results);
        // smallest def wins over the big one; impl bridge and cross-file caller ride along
        assert!(expansions.contains(&"small_def.rs".to_string()), "{expansions:?}");
        assert!(!expansions.contains(&"big_def.rs".to_string()));
        assert!(expansions.contains(&"impl.rs".to_string()));
        assert!(expansions.contains(&"caller.rs".to_string()));
        assert_eq!(expansions.len(), 3);
    }

    #[test]
    fn expansion_skips_infrastructure_grade_symbols() {
        let mut chunks = vec![chunk_with(
            "use shared_util;",
            "svc.rs",
            &["UserService"],
            &["shared_util"],
            &[],
        )];
        for i in 0..20 {
            chunks.push(chunk_with(
                "calls util",
                &format!("gen{i}.rs"),
                &[],
                &["shared_util"],
                &[],
            ));
        }
        chunks.push(chunk_with("the util", "util.rs", &["shared_util"], &[], &[]));
        let mut results = vec![SearchResult {
            chunk: chunks[0].clone(),
            score: 1.0,
            match_lines: vec![],
            channels: None,
            expansion: false,
        }];
        expand_relations(&mut results, &chunks, None);
        assert!(
            expansion_paths(&results).is_empty(),
            "a symbol invoked from 20 files is generic noise, not an expansion target"
        );
    }

    #[test]
    fn expansion_never_reseats_picked_chunks() {
        let picked = chunk_with("calls helper", "a.rs", &["UserService"], &["helper"], &[]);
        let def = chunk_with("the helper", "b.rs", &["helper"], &[], &[]);
        let chunks = vec![picked.clone(), def];
        let mut results = vec![SearchResult {
            chunk: picked.clone(),
            score: 1.0,
            match_lines: vec![],
            channels: None,
            expansion: false,
        }];
        expand_relations(&mut results, &chunks, None);
        assert_eq!(results.len(), 2, "the referenced def is new, the pick is never re-added");
        assert_eq!(
            results.iter().filter(|r| r.chunk.file_path == "a.rs").count(),
            1,
            "the picked chunk must appear exactly once"
        );
        assert_eq!(expansion_paths(&results), vec!["b.rs".to_string()]);
    }
}
