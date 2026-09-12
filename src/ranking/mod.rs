pub mod boosting;
pub mod paths;
pub mod penalties;
pub mod weighting;

/// Per-file coverage cap for the file-aggregation / coverage-selection passes
/// (aggregate_file_scores, rerank_topk). Default 1 keeps the CLI/benchmark
/// contract (one representative chunk per file); the MCP server raises it to 2
/// at startup because its agents read snippets directly instead of following
/// up with file reads. Resolved once per call: an explicit override wins, then
/// the SEMBLE_COVERAGE_MAX_PER_FILE env var, then 1 — so tests and power users
/// keep the env knob while tool calls never mutate process state.
static COVERAGE_OVERRIDE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn coverage_max_per_file() -> usize {
    use std::sync::atomic::Ordering;
    let overridden = COVERAGE_OVERRIDE.load(Ordering::Relaxed);
    if overridden > 0 {
        return overridden;
    }
    std::env::var("SEMBLE_COVERAGE_MAX_PER_FILE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1)
}

pub fn set_coverage_max_per_file(n: usize) {
    use std::sync::atomic::Ordering;
    COVERAGE_OVERRIDE.store(n.max(1), Ordering::Relaxed);
}

pub fn clear_coverage_max_per_file() {
    use std::sync::atomic::Ordering;
    COVERAGE_OVERRIDE.store(0, Ordering::Relaxed);
}

pub use boosting::{aggregate_file_scores, apply_query_boost, boost_multi_chunk_files};
pub use paths::{
    action_filename_path_scores, agent_contract_path_score, api_intent_path_score,
    build_path_semantic_index, build_path_stats, default_transform_path_score, file_path_scores,
    file_path_scores_with_stats, file_version_scores, file_version_scores_with_stats,
    filename_path_scores, focused_intent_path_score, identifier_path_score,
    issue_file_path_scores, issue_file_path_scores_for_paths, demo_tree_penalty,
    language_path_score, module_overview_path_score, version_variant_path_score,
    PathSemanticIndex, PathStats,
};
pub use penalties::rerank_topk;
pub use weighting::resolve_alpha;
