use std::collections::HashMap;
use std::path::Path;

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
const NON_CODE_PENALTY: f64 = 0.2;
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

    for (&idx, &score) in scores {
        let penalty = if penalise_paths {
            let fp = chunks[idx].file_path.as_str();
            *penalty_cache
                .entry(fp)
                .or_insert_with(|| file_path_penalty(fp, test_penalty, example_penalty))
        } else {
            1.0
        };
        penalised.push((idx, score * penalty));
    }

    penalised.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| chunks[a.0].file_path.cmp(&chunks[b.0].file_path))
            .then_with(|| chunks[a.0].start_line.cmp(&chunks[b.0].start_line))
    });

    // Search results are consumed as file locations by agents.  Returning two
    // chunks from the same file spends result slots without adding a new place
    // to inspect, so select at most one representative chunk per file.  The
    // highest-scoring chunk is encountered first because `penalised` is sorted.
    let mut selected_files: HashMap<&str, ()> = HashMap::new();
    let mut selected: Vec<(f64, usize)> = Vec::with_capacity(top_k);

    for &(idx, pen_score) in &penalised {
        let fp = chunks[idx].file_path.as_str();
        if selected_files.contains_key(fp) {
            continue;
        }
        selected_files.insert(fp, ());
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
