use std::collections::HashMap;

use ndarray::Array1;

use crate::bm25::Bm25Index;
use crate::encoder::{SemanticIndex, StaticEncoder};
use crate::graph::DependencyGraph;
use crate::ranking::boosting::is_symbol_query;
use crate::ranking::{
    action_filename_path_scores, aggregate_file_scores, api_intent_path_score, apply_query_boost,
    default_transform_path_score, file_path_scores, file_version_scores, filename_path_scores,
    focused_intent_path_score, identifier_path_score, language_path_score,
    module_overview_path_score, rerank_topk, resolve_alpha, version_variant_path_score,
};
use crate::tokens::{
    contains_cjk, extract_focused_query, is_architecture_query, semantic_query, tokenize_query,
};
use crate::types::{Chunk, MatchLine, SearchResult};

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

fn normalize_scores(scores: &HashMap<usize, f64>) -> HashMap<usize, f64> {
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

fn expand_query_tokens(tokens: &[String]) -> Vec<String> {
    let mut expanded = tokens.to_vec();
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

    let mut file_has_match: HashMap<&str, f64> = HashMap::new();
    for (idx, chunk) in chunks.iter().enumerate() {
        let content_lower = chunk.content.to_lowercase();
        if keywords.iter().any(|kw| content_lower.contains(kw)) {
            let score = scores.get(&idx).copied().unwrap_or(0.001);
            let fp = chunk.file_path.as_str();
            let entry = file_has_match.entry(fp).or_insert(0.0);
            if score > *entry {
                *entry = score;
            }
        }
    }

    for (idx, chunk) in chunks.iter().enumerate() {
        let content_lower = chunk.content.to_lowercase();
        let match_count = keywords
            .iter()
            .filter(|kw| content_lower.contains(kw.as_str()))
            .count();
        if match_count == 0 {
            continue;
        }
        if let Some(existing) = scores.get_mut(&idx) {
            let boost = *existing * 0.3 * match_count as f64;
            *existing += boost;
        } else if let Some(&file_score) = file_has_match.get(chunk.file_path.as_str()) {
            scores.insert(idx, file_score * (0.8 + 0.2 * match_count as f64));
        }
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

fn boost_from_graph(scores: &mut HashMap<usize, f64>, chunks: &[Chunk], graph: &DependencyGraph) {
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

    let boost = max_score * 0.3;
    for (top_fp, _) in &top_files {
        let dependents = graph.dependents(top_fp);
        if let Some(node) = graph.deps(top_fp) {
            for dep in &node.depends_on {
                for (idx, chunk) in chunks.iter().enumerate() {
                    if chunk.file_path == *dep && !scores.contains_key(&idx) {
                        scores.insert(idx, boost * 0.5);
                    }
                }
            }
        }
        for dep_fp in dependents {
            for (idx, chunk) in chunks.iter().enumerate() {
                if chunk.file_path == dep_fp && !scores.contains_key(&idx) {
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
            }
        })
        .collect();

    filter_low_scores(results)
}

#[cfg(test)]
mod tests {
    use super::*;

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
const REGION_CONTEXT_LINES: usize = 10;
const REGION_WINDOW_LINES: usize = 96;
const REGION_WINDOW_STEP: usize = 48;
const MAX_WINDOWS_PER_CHUNK: usize = 12;

fn cosine_similarity(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
    let norm_a = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a < 1e-12 || norm_b < 1e-12 {
        return 0.0;
    }
    a.dot(b) / (norm_a * norm_b)
}

/// Pick the emitted span for a large result chunk by sliding an embedding
/// window over its content and keeping the region semantically closest to the
/// query. Falls back to the keyword-densest window when encoding fails.
fn semantic_region_span(
    chunk: &Chunk,
    encoder: &StaticEncoder,
    query_embedding: &Array1<f32>,
    match_lines: &[MatchLine],
) -> (usize, usize) {
    let chunk_lines = chunk.end_line.saturating_sub(chunk.start_line) + 1;
    if chunk_lines <= MAX_REGION_LINES {
        return (chunk.start_line, chunk.end_line);
    }
    let lines: Vec<&str> = chunk.content.lines().collect();
    if lines.is_empty() {
        return (chunk.start_line, chunk.end_line);
    }
    let mut window_texts: Vec<String> = Vec::new();
    let mut index = 0usize;
    while index < lines.len() && window_texts.len() < MAX_WINDOWS_PER_CHUNK {
        let end_index = (index + REGION_WINDOW_LINES).min(lines.len());
        window_texts.push(lines[index..end_index].join(" "));
        index += REGION_WINDOW_STEP;
    }
    let embeddings = match encoder.encode_batch(&window_texts) {
        Ok(embeddings) if embeddings.nrows() == window_texts.len() => embeddings,
        _ => return trimmed_region_span(chunk, match_lines),
    };
    let mut best_sim = f32::NEG_INFINITY;
    let mut best_start_index = 0usize;
    for (window, embedding) in embeddings.rows().into_iter().enumerate() {
        let similarity = cosine_similarity(&embedding.to_owned(), query_embedding);
        if similarity > best_sim {
            best_sim = similarity;
            best_start_index = window * REGION_WINDOW_STEP;
        }
    }
    if !best_sim.is_finite() {
        return trimmed_region_span(chunk, match_lines);
    }
    let abs_start = (chunk.start_line + best_start_index).max(chunk.start_line);
    let abs_end = chunk.start_line + (best_start_index + REGION_WINDOW_LINES).min(lines.len()) - 1;
    let half_slack = (MAX_REGION_LINES - REGION_WINDOW_LINES) / 2;
    let start = abs_start.saturating_sub(half_slack).max(chunk.start_line);
    let end = (abs_end + half_slack).min(chunk.end_line);
    (start, end)
}

fn trimmed_region_span(chunk: &Chunk, match_lines: &[MatchLine]) -> (usize, usize) {
    let chunk_lines = chunk.end_line.saturating_sub(chunk.start_line) + 1;
    if match_lines.is_empty() || chunk_lines <= MAX_REGION_LINES {
        return (chunk.start_line, chunk.end_line);
    }
    let mut lines: Vec<usize> = match_lines.iter().map(|m| m.line).collect();
    lines.sort_unstable();
    // Cover every query-matched cluster when their spread fits the cap so
    // sibling core regions are not amputated; otherwise tighten around the
    // median match.
    let spread = lines[lines.len() - 1].saturating_sub(lines[0]) + 2 * REGION_CONTEXT_LINES;
    if spread <= MAX_REGION_LINES {
        let start = lines[0]
            .saturating_sub(REGION_CONTEXT_LINES)
            .max(chunk.start_line);
        let end = (lines[lines.len() - 1] + REGION_CONTEXT_LINES).min(chunk.end_line);
        return (start, end);
    }
    let center = lines[lines.len() / 2];
    let _ = center;
    // Slide a capped window over the chunk and keep the one containing the
    // most matched lines; densest query evidence beats the median guess.
    let mut best_start = chunk.start_line;
    let mut best_count = 0usize;
    let mut cursor = chunk.start_line;
    let last_start = chunk.end_line.saturating_sub(MAX_REGION_LINES - 1);
    while cursor <= last_start {
        let window_end = cursor + MAX_REGION_LINES - 1;
        let count = lines
            .iter()
            .filter(|&&line| line >= cursor && line <= window_end)
            .count();
        if count > best_count {
            best_count = count;
            best_start = cursor;
        }
        cursor += 10;
    }
    let start = best_start
        .saturating_sub(REGION_CONTEXT_LINES)
        .max(chunk.start_line);
    let end = (best_start + MAX_REGION_LINES - 1 + REGION_CONTEXT_LINES).min(chunk.end_line);
    (start, end)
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
) -> Vec<SearchResult> {
    let alpha_weight = resolve_alpha(query, alpha);
    // Long issue-style queries explore under a line budget, so their emitted
    // regions are trimmed around query matches; short queries keep full chunks.
    let focused_view = extract_focused_query(query);
    // Keep a wider candidate pool than the final result count.  A file may
    // have many chunks, and a narrow chunk-level pool can exclude the only
    // relevant chunk before file-level reranking has a chance to select it.
    let candidate_count = top_k.saturating_mul(10).max(200);

    let semantic_text = semantic_query(query);
    let query_embedding = match encoder.encode_single(&semantic_text) {
        Ok(e) => e,
        Err(_) => {
            return search_bm25(query, bm25_index, chunks, top_k, selector);
        }
    };
    let semantic_results = semantic_index.query(&query_embedding, candidate_count, selector);
    let semantic_scores: HashMap<usize, f64> = semantic_results
        .iter()
        .map(|&(idx, dist)| (idx, (1.0 - dist) as f64))
        .collect();
    let tokens = expand_query_tokens(&tokenize_query(query));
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
        indexed.into_iter().collect()
    } else {
        HashMap::new()
    };

    let norm_semantic = normalize_scores(&semantic_scores);
    let norm_bm25 = normalize_scores(&bm25_scores);

    let all_indices: std::collections::HashSet<usize> = norm_semantic
        .keys()
        .chain(norm_bm25.keys())
        .cloned()
        .collect();
    let mut combined: HashMap<usize, f64> = HashMap::new();
    for idx in all_indices {
        let sem = norm_semantic.get(&idx).copied().unwrap_or(0.0);
        let bm = norm_bm25.get(&idx).copied().unwrap_or(0.0);
        combined.insert(idx, alpha_weight * sem + (1.0 - alpha_weight) * bm);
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
    let ranking_query = semantic_text;
    apply_query_boost(&mut combined, &ranking_query, chunks);
    boost_sibling_chunks(&mut combined, chunks, &ranking_query);

    if let Some(g) = graph {
        boost_from_graph(&mut combined, chunks, g);
    }

    let aggregated = aggregate_file_scores(&combined, chunks);
    let best_aggregate = aggregated.values().copied().fold(0.0, f64::max);
    let path_scores = if is_symbol_query(query) {
        HashMap::new()
    } else {
        file_path_scores(query, chunks)
    };
    let path_weight = path_score_weight(query);
    let version_scores = file_version_scores(query, chunks);
    let candidate_paths = aggregated
        .keys()
        .map(|&idx| chunks[idx].file_path.as_str())
        .collect::<Vec<_>>();
    let filename_scores = filename_path_scores(query, &candidate_paths);
    let action_filename_scores = action_filename_path_scores(query, &candidate_paths);
    let combined: HashMap<usize, f64> = aggregated
        .into_iter()
        .map(|(idx, score)| {
            let evidence = if best_aggregate > 0.0 {
                score / best_aggregate
            } else {
                0.0
            };
            let path_score = path_scores
                .get(chunks[idx].file_path.as_str())
                .copied()
                .unwrap_or(0.0);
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
            (
                idx,
                evidence
                    + path_weight * path_score
                    + API_INTENT_PATH_WEIGHT * api_path_score
                    + IDENTIFIER_PATH_WEIGHT * identifier_score
                    + LANGUAGE_PATH_WEIGHT * language_score
                    + FILENAME_PATH_WEIGHT * filename_score
                    + ACTION_FILENAME_PATH_WEIGHT * action_filename_score
                    + MODULE_OVERVIEW_PATH_WEIGHT * module_overview_score
                    + DEFAULT_TRANSFORM_PATH_WEIGHT * default_transform_score
                    + FOCUSED_INTENT_PATH_WEIGHT * focused_intent_score
                    + VERSION_PATH_WEIGHT * version_score
                    + VERSION_VARIANT_PATH_WEIGHT * variant_score,
            )
        })
        .collect();
    let ranked = rerank_topk(&combined, chunks, top_k, alpha_weight < 1.0, query);

    let results: Vec<SearchResult> = ranked
        .into_iter()
        .map(|(idx, score)| {
            let match_lines = find_match_lines(&chunks[idx], query);
            let mut chunk = chunks[idx].clone();
            if focused_view.is_some() {
                let (start, end) =
                    semantic_region_span(&chunk, encoder, &query_embedding, &match_lines);
                chunk.start_line = start;
                chunk.end_line = end;
            }
            SearchResult {
                chunk,
                score,
                match_lines,
            }
        })
        .collect();

    filter_low_scores(results)
}
