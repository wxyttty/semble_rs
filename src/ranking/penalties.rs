use std::collections::HashMap;
use std::path::Path;

use std::rc::Rc;

use once_cell::sync::Lazy;
use regex::Regex;

use crate::types::Chunk;

static TEST_FILE_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(concat!(
        r"(?:^|/)",
        r"(?:",
        r"test_[^/]*\.py",
        r"|[^/]*_test\.py",
        r"|[^/]*_test\.go",
        r"|[^/]*Tests?\.java",
        r"|[^/]*Test\.php",
        r"|[^/]*_spec\.rb",
        r"|[^/]*_test\.rb",
        r"|[^/]*\.test\.[jt]sx?",
        r"|[^/]*\.spec\.[jt]sx?",
        r"|[^/]*Tests?\.kt",
        r"|[^/]*Spec\.kt",
        r"|[^/]*Tests?\.swift",
        r"|[^/]*Spec\.swift",
        r"|[^/]*Tests?\.cs",
        r"|test_[^/]*\.cpp",
        r"|[^/]*_test\.cpp",
        r"|test_[^/]*\.c",
        r"|[^/]*_test\.c",
        r"|[^/]*Spec\.scala",
        r"|[^/]*Suite\.scala",
        r"|[^/]*Test\.scala",
        r"|[^/]*_test\.dart",
        r"|test_[^/]*\.dart",
        r"|[^/]*_spec\.lua",
        r"|[^/]*_test\.lua",
        r"|test_[^/]*\.lua",
        r"|test_helpers?[^/]*\.\w+",
        r")$",
    ))
    .unwrap()
});

static TEST_DIR_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?:^|/)(?:tests?|__tests__|spec|testing)(?:/|$)").unwrap());

static COMPAT_DIR_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?:^|/)(?:compat|_compat|legacy)(?:/|$)").unwrap());

static EXAMPLES_DIR_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?:^|/)(?:_?examples?|docs?_src)(?:/|$)").unwrap());
static EXAMPLE_INTENT_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)\bexamples?\b").unwrap());

static TYPE_DEFS_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\.d\.ts$").unwrap());

const STRONG_PENALTY: f64 = 0.3;
const MODERATE_PENALTY: f64 = 0.5;
const MILD_PENALTY: f64 = 0.7;
const TEST_INTENT_PENALTY: f64 = 0.5;

static TEST_INTENT_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(concat!(
        r"(?i)\b(?:test|tests|tested|testing|spec|specs|vitest|jest|pytest|junit|",
        r"fixture|fixtures|mock|mocks|e2e|snapshot|snapshots|harness|assertion|assertions)\b",
    ))
    .unwrap()
});

const REEXPORT_FILENAMES: &[&str] = &["__init__.py", "package-info.java"];

// Prose and config files compete for result slots against code without usually being the
// answer a code query wants; demote them so five results stay code-biased while still
// letting a clearly-relevant README win when its evidence is strong. Ported from upstream
// semble (NON_CODE_PENALTY): searching an everything-index is worse than a code-only one
// not because extra files confuse retrieval but because they take slots.
const NON_CODE_PENALTY: f64 = 0.1;
// Queries that explicitly ask for an artifact ("数据库升级脚本在哪", "migration
// script", "config file") invert the usual prior: the non-code file IS the
// answer. Matched extensions skip NON_CODE_PENALTY and take a positive boost,
// because raw evidence in a DDL/YAML file is typically thinner than in the
// Java/TS identifiers sharing its topic tokens.
const ARTIFACT_INTENT_BOOST: f64 = 3.0;
const ARTIFACT_INTENT_FLOOR: f64 = 0.6;
// (kept for tuning history) former combined boost was 15x and displaced golds
static ARTIFACT_SCRIPT_INTENT_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(concat!(
        r"(?i)(?:脚本|建表|建库|升级脚本|迁移脚本|表结构|schema\b|\bmigrations?\b|",
        r"\bddl\b|\.sql\b|sql\s*(?:script|file|脚本))"
    ))
    .unwrap()
});
static ARTIFACT_DOCS_INTENT_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(concat!(
        r"(?i)(?:说明文档|使用文档|接口文档|文档里|文档在哪|帮助文档|哪份文档|",
        r"文档写明|文档中(?:有|说|写)|",
        r"\bdocumentation\b|\bdocumented\b|\breadme\b|\bdocs?\s+(?:file|page|for|say|mention)|in\s+the\s+docs?\b)"
    ))
    .unwrap()
});
static ARTIFACT_CONFIG_INTENT_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(concat!(
        r"(?i)(?:配置文件|配置在哪|配置项|(?:maven|gradle|spring)\s*(?:配置|bom)?|依赖版本|",
        r"\bbom\b|\bpom\.xml\b|",
        r"\bconfig(?:uration)?\s+(?:file|entry|option|value)s?\b|\bsettings?\s+file\b)"
    ))
    .unwrap()
});

/// Extension allow-list for a detected artifact intent, if any.
pub fn artifact_intent_extensions(query: &str) -> Option<&'static [&'static str]> {
    // Kill switch for A/B isolation and emergency disable.
    if std::env::var("SEMBLE_ARTIFACT").ok().as_deref() == Some("off") {
        return None;
    }
    if ARTIFACT_SCRIPT_INTENT_RE.is_match(query) {
        Some(&["sql", "sh", "bash", "ps1"])
    } else if ARTIFACT_DOCS_INTENT_RE.is_match(query) {
        Some(&["md", "rst", "txt"])
    } else if ARTIFACT_CONFIG_INTENT_RE.is_match(query) {
        Some(&["yaml", "yml", "toml", "ini", "properties", "json", "xml"])
    } else {
        None
    }
}

pub fn path_extension(file_path: &str) -> &str {
    let name = file_path.rsplit('/').next().unwrap_or(file_path);
    match name.rfind('.') {
        Some(dot) => &name[dot + 1..],
        None => "",
    }
}
// Agent contracts are Markdown written for coding agents and are indexed on
// purpose; extensionless build definitions are code by convention. Both are
// exempt from the slot penalty.
const AGENT_CONTRACT_FILENAMES: &[&str] = &["agents.md", "claude.md"];

fn is_code_path(file_path: &str) -> bool {
    let name = file_path.replace('\\', "/");
    let name = name.rsplit('/').next().unwrap_or(&name);
    let lower = name.to_ascii_lowercase();
    if AGENT_CONTRACT_FILENAMES.contains(&lower.as_str()) {
        return true;
    }
    if let Some(category) = crate::file_walker::category_for_path(file_path) {
        return category == crate::file_walker::FileCategory::Code;
    }
    matches!(
        lower.as_str(),
        "makefile" | "gnumakefile" | "dockerfile" | "containerfile"
    )
}


pub fn rerank_topk(
    scores: &HashMap<usize, f64>,
    chunks: &[Chunk],
    top_k: usize,
    penalise_paths: bool,
    query: &str,
) -> Vec<(usize, f64)> {
    if scores.is_empty() {
        return Vec::new();
    }

    let mut penalty_cache: HashMap<&str, f64> = HashMap::new();
    let mut penalised: Vec<(usize, f64)> = Vec::with_capacity(scores.len());
    let test_penalty = test_penalty_for_query(query);
    let example_penalty = example_penalty_for_query(query);
    // CJK alias concepts extend the artifact surface: "变更历史" names a
    // docs artifact exactly like the English intent regexes do, so its
    // extensions get the same slot-penalty exemption and rerank-time floor.
    let alias_exts = if std::env::var("SEMBLE_CJK_ALIAS").ok().as_deref() != Some("off") {
        crate::search::cjk_filename_alias_exts(query)
    } else {
        None
    };
    let artifact_exts: Option<Rc<[&str]>> = match (
        artifact_intent_extensions(query),
        alias_exts,
    ) {
        (Some(builtin), Some(alias)) => {
            let mut merged: Vec<&str> = builtin.to_vec();
            merged.extend_from_slice(alias);
            Some(merged.into())
        }
        (Some(builtin), None) => Some(builtin.to_vec().into()),
        (None, Some(alias)) => Some(alias.to_vec().into()),
        (None, None) => None,
    };

    for (&idx, &score) in scores {
        let penalty = if penalise_paths {
            let fp = chunks[idx].file_path.as_str();
            let fp = chunks[idx].file_path.as_str();
            let ext_match = artifact_exts
                .as_ref()
                .is_some_and(|exts| exts.contains(&path_extension(fp)));
            let mut penalty = if penalise_paths && !ext_match {
                *penalty_cache
                    .entry(fp)
                    .or_insert_with(|| file_path_penalty(fp, test_penalty, example_penalty))
            } else {
                // Matching artifacts skip the slot penalty entirely; the floor
                // below positions them under a strong code answer.
                1.0
            };
            penalty
        } else {
            1.0
        };
        penalised.push((idx, score * penalty));
    }

    // Artifact intent with thin lexical evidence (a DDL file vs Java classes
    // sharing its topic tokens): boost alone may not close the gap. Floor
    // matching-extension entries at a fraction of the best score so the
    // likely-answer artifact is visible; internal ordering among candidates
    // still follows their own scores.
    if let Some(exts) = artifact_exts.as_deref() {
        // Floor relative to the best NON-artifact score: artifacts complement
        // a strong code answer without ever displacing it.
        let best_other: Option<f64> = penalised
            .iter()
            .filter(|(idx, _)| {
                !exts.contains(&path_extension(chunks[*idx].file_path.as_str()))
            })
            .map(|(_, sc)| *sc)
            .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let best_other =
            best_other.or_else(|| {
            penalised
                .iter()
                .map(|(_, sc)| sc)
                .copied()
                .fold(None::<f64>, |acc: Option<f64>, x| {
                    Some(match acc {
                        Some(a) if a >= x => a,
                        _ => x,
                    })
                })
        });
        if let Some(best_other) = best_other {
            let floor = best_other * ARTIFACT_INTENT_FLOOR;
            for entry in penalised.iter_mut() {
                let ext = path_extension(chunks[entry.0].file_path.as_str());
                if exts.contains(&ext) && entry.1 < floor {
                    entry.1 = floor;
                }
            }
        }
    }

    penalised.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| chunks[a.0].file_path.cmp(&chunks[b.0].file_path))
            .then_with(|| chunks[a.0].start_line.cmp(&chunks[b.0].start_line))
    });

    // Search results are consumed as file locations by agents.  Returning two
    // chunks from the same file spends result slots without adding a new place
    // to inspect, so the first pass selects one representative chunk per file.
    // The highest-scoring chunk is encountered first because `penalised` is
    // sorted. When files run out before top_k, a second pass backfills each
    // file's next-best NON-OVERLAPPING chunk (OCE CoverageSelector-style):
    // boost_sibling_chunks lifts those siblings into the pool, so dropping
    // them unconditionally wastes that work — a 3000-line file's second
    // relevant region can otherwise never reach the agent.
    let max_per_file = std::env::var("SEMBLE_COVERAGE_MAX_PER_FILE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    let overlap_threshold = std::env::var("SEMBLE_COVERAGE_OVERLAP")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.6);
    // file -> selected (start, end) spans, for overlap suppression.
    let mut selected_spans: HashMap<&str, Vec<(usize, usize)>> = HashMap::new();
    let mut selected: Vec<(f64, usize)> = Vec::with_capacity(top_k);

    for &(idx, pen_score) in &penalised {
        let fp = chunks[idx].file_path.as_str();
        let count = selected_spans.entry(fp).or_default().len();
        if count >= max_per_file {
            continue;
        }
        let span = (chunks[idx].start_line, chunks[idx].end_line);
        if overlap_threshold > 0.0
            && selected_spans[fp]
                .iter()
                .any(|&(s, e)| spans_overlap(span, (s, e), overlap_threshold))
        {
            continue;
        }
        selected_spans.get_mut(fp).expect("entry just created").push(span);
        selected.push((pen_score, idx));
        if selected.len() >= top_k {
            break;
        }
    }

    selected.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    selected
        .into_iter()
        .take(top_k)
        .map(|(score, idx)| (idx, score))
        .collect()
}

/// Fraction of the shorter span that overlaps an already-selected span
/// above which a candidate is suppressed (OCE CoverageSelector default).
fn spans_overlap(
    a: (usize, usize),
    b: (usize, usize),
    threshold: f64,
) -> bool {
    let overlap = a.1.min(b.1).saturating_sub(a.0.max(b.0).saturating_sub(1));
    if overlap == 0 {
        return false;
    }
    let shorter = (a.1 - a.0 + 1).min(b.1 - b.0 + 1);
    (overlap as f64 / shorter as f64) >= threshold
}

/// Whether a path names a test file or lives in a test directory; used by
/// the navigate `tests` relation and available to other consumers.
pub fn is_test_path(file_path: &str) -> bool {
    let normalised = file_path.replace('\\', "/");
    TEST_FILE_RE.is_match(&normalised) || TEST_DIR_RE.is_match(&normalised)
}

fn test_penalty_for_query(query: &str) -> f64 {
    let lower = query.trim().to_ascii_lowercase();
    let cjk_test_intent = [
        "\u{6d4b}\u{8bd5}",
        "\u{5939}\u{5177}",
        "\u{7528}\u{4f8b}",
        "\u{5feb}\u{7167}",
        "\u{65ad}\u{8a00}",
    ];
    let has_test_intent = TEST_INTENT_RE.is_match(query)
        || cjk_test_intent.iter().any(|marker| query.contains(marker));
    let diagnostic = ["failed", "failure", "error", "cannot", "can't"]
        .iter()
        .any(|marker| lower.contains(marker))
        || ["\u{5931}\u{8d25}", "\u{9519}\u{8bef}", "\u{4e0d}\u{80fd}"]
            .iter()
            .any(|marker| query.contains(marker));
    let explicit_test_focus = ["test ", "tests ", "testing ", "spec ", "specs "]
        .iter()
        .any(|prefix| lower.starts_with(prefix))
        || [" test", " tests", " spec", " specs"]
            .iter()
            .any(|suffix| lower.ends_with(suffix))
        || lower.contains("test helper")
        || lower.contains("test suite")
        || query.starts_with("\u{6d4b}\u{8bd5}")
        || query.ends_with("\u{6d4b}\u{8bd5}")
        || query.contains("\u{6d4b}\u{8bd5} helper");
    if has_test_intent && (!diagnostic || explicit_test_focus) {
        TEST_INTENT_PENALTY
    } else {
        STRONG_PENALTY
    }
}

fn example_penalty_for_query(query: &str) -> f64 {
    if EXAMPLE_INTENT_RE.is_match(query) {
        1.0
    } else {
        STRONG_PENALTY
    }
}

fn file_path_penalty(file_path: &str, test_penalty: f64, example_penalty: f64) -> f64 {
    let normalised = file_path.replace('\\', "/");
    let mut penalty = 1.0;

    if TEST_FILE_RE.is_match(&normalised) || TEST_DIR_RE.is_match(&normalised) {
        penalty *= test_penalty;
    }
    if let Some(name) = Path::new(file_path).file_name().and_then(|n| n.to_str()) {
        if REEXPORT_FILENAMES.contains(&name) {
            penalty *= MODERATE_PENALTY;
        }
    }
    if COMPAT_DIR_RE.is_match(&normalised) {
        penalty *= STRONG_PENALTY;
    }
    if EXAMPLES_DIR_RE.is_match(&normalised) {
        penalty *= example_penalty;
    }
    if TYPE_DEFS_RE.is_match(&normalised) {
        penalty *= MILD_PENALTY;
    }
    if !is_code_path(&normalised) {
        penalty *= NON_CODE_PENALTY;
    }

    penalty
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
    fn rerank_selects_one_chunk_per_file() {
        let chunks = vec![
            chunk("src/a.rs", 1),
            chunk("src/a.rs", 20),
            chunk("src/b.rs", 1),
        ];
        let scores = HashMap::from([(0, 1.0), (1, 0.9), (2, 0.8)]);

        let results = rerank_topk(&scores, &chunks, 3, false, "implementation");

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, 0);
        assert_eq!(results[1].0, 2);
    }

    #[test]
    fn coverage_backfill_returns_second_chunk_of_same_file() {
        // 非重叠行区间：max2 时同文件第二块按分插序入选（0.9 > b 0.8）。
        let chunks = vec![
            chunk("src/a.rs", 1),
            chunk("src/a.rs", 20),
            chunk("src/b.rs", 1),
        ];
        let scores = HashMap::from([(0, 1.0), (1, 0.9), (2, 0.8)]);

        std::env::set_var("SEMBLE_COVERAGE_MAX_PER_FILE", "2");
        let results = rerank_topk(&scores, &chunks, 3, false, "implementation");
        std::env::remove_var("SEMBLE_COVERAGE_MAX_PER_FILE");

        assert_eq!(results.len(), 3);
        assert_eq!(results[0].0, 0);
        assert_eq!(results[1].0, 1, "a.rs secondary ranks by its own score");
        assert_eq!(results[2].0, 2);
    }

    #[test]
    fn coverage_backfill_suppresses_overlapping_spans() {
        // 同文件两块行区间完全重叠（同为 1-2）：重叠率 1.0 ≥ 0.6 →
        // max2 也不得回填。
        let chunks = vec![chunk("src/a.rs", 1), chunk("src/a.rs", 1)];
        let scores = HashMap::from([(0, 1.0), (1, 0.9)]);

        std::env::set_var("SEMBLE_COVERAGE_MAX_PER_FILE", "2");
        let results = rerank_topk(&scores, &chunks, 2, false, "implementation");
        std::env::remove_var("SEMBLE_COVERAGE_MAX_PER_FILE");

        assert_eq!(results.len(), 1);
    }

    #[test]
    fn rerank_applies_path_penalty_before_deduplication() {
        let chunks = vec![chunk("tests/a.rs", 1), chunk("src/b.rs", 1)];
        let scores = HashMap::from([(0, 1.0), (1, 0.8)]);

        let results = rerank_topk(&scores, &chunks, 1, true, "implementation");

        assert_eq!(results[0].0, 1);
    }

    #[test]
    fn rerank_softens_test_penalty_for_test_queries() {
        let chunks = vec![chunk("tests/a.rs", 1), chunk("src/b.rs", 1)];
        let scores = HashMap::from([(0, 1.0), (1, 0.45)]);

        let results = rerank_topk(&scores, &chunks, 1, true, "tests for traversal");

        assert_eq!(results[0].0, 0);
        assert_eq!(
            test_penalty_for_query("\u{9012}\u{5f52}\u{904d}\u{5386}\u{6d4b}\u{8bd5}"),
            TEST_INTENT_PENALTY
        );
        assert_eq!(
            test_penalty_for_query("cache save failure fallback tests \u{5728}\u{54ea}\u{91cc}"),
            STRONG_PENALTY
        );
    }

    #[test]
    fn rerank_softens_example_penalty_for_example_queries() {
        let chunks = vec![chunk("src/lib.rs", 1), chunk("examples/is_same_file.rs", 1)];
        let scores = HashMap::from([(0, 0.9), (1, 0.95)]);

        let results = rerank_topk(
            &scores,
            &chunks,
            1,
            true,
            "example checks whether two paths refer to the same file",
        );

        assert_eq!(results[0].0, 1);
        assert_eq!(example_penalty_for_query("example lookup"), 1.0);
        assert_eq!(
            example_penalty_for_query("lookup implementation"),
            STRONG_PENALTY
        );
    }

    #[test]
    fn non_code_files_are_demoted_but_contracts_exempt() {
        assert!(!is_code_path("docs/README.md"));
        assert!(is_code_path("src/lib.rs"));
        assert!(is_code_path("AGENTS.md"));
        assert!(is_code_path("deploy/Dockerfile"));
        assert!(!is_code_path("config/settings.yaml"));
        let chunks = vec![chunk("README.md", 1), chunk("src/real.py", 1)];
        let scores = HashMap::from([(0, 0.9), (1, 0.85)]);
        let results = rerank_topk(&scores, &chunks, 2, true, "how is auth handled in the source");
        // The README's raw score edge loses to the non-code slot penalty.
        assert_eq!(results[0].0, 1);
    }
}

