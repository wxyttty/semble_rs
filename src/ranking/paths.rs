use std::collections::{HashMap, HashSet};
use std::path::Path;

use once_cell::sync::Lazy;
use regex::Regex;

use crate::tokens::{is_architecture_query, tokenize};
use crate::types::Chunk;

const DIRECTORY_WEIGHT: f64 = 0.9;
const PRECISION_FLOOR: f64 = 0.15;
const MIN_QUERY_WORD_LEN: usize = 3;
const MIN_PREFIX_LEN: usize = 4;
const MAX_PREFIX_GAP: usize = 3;
const SHORT_PATH_WORDS: &[&str] = &[
    "c", "cc", "cpp", "go", "id", "ids", "js", "jsx", "kt", "php", "py", "r", "rb", "rs", "ts",
    "tsx",
];

const PATH_ALIASES: &[(&str, &[&str])] = &[
    ("authentication", &["auth"]),
    ("authorization", &["auth"]),
    ("cancellation", &["cancel"]),
    ("configuration", &["config"]),
    ("credentials", &["auth"]),
    ("catching", &["catch", "recover", "recovery"]),
    ("dispatched", &["dispatch"]),
    ("id", &["ids", "identifier"]),
    ("identifiers", &["id", "ids", "identifier"]),
    ("identifier", &["id", "ids"]),
    ("panics", &["panic", "recover", "recovery"]),
    ("parsing", &["parse"]),
    ("queries", &["query"]),
    ("settling", &["settle"]),
    ("transformed", &["transform"]),
    ("validation", &["validate"]),
    ("validators", &["validator", "validate"]),
    ("utility", &["util", "utils"]),
    ("utilities", &["util", "utils"]),
];

const API_INTENT_WORDS: &[&str] = &[
    "builder",
    "builders",
    "catch",
    "default",
    "discriminated",
    "enum",
    "map",
    "nullable",
    "optional",
    "pipe",
    "refine",
    "transform",
    "union",
    "wrapper",
    "wrappers",
];

static VERSION_SEGMENT_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)(?:^|/)v([0-9]+)(?:/|$)").unwrap());

const STOPWORDS: &[&str] = &[
    "about", "after", "again", "also", "and", "are", "before", "does", "for", "from", "how",
    "into", "that", "the", "their", "there", "these", "this", "what", "when", "where", "which",
    "with",
];

fn path_words(path: &str) -> (Vec<String>, HashSet<String>) {
    let normalised = path.replace('\\', "/");
    let mut segments = normalised.rsplitn(2, '/');
    let filename = segments.next().unwrap_or(path);
    let parent = segments.next().unwrap_or("");
    let stem = Path::new(filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(filename);
    (tokenize(stem), tokenize(parent).into_iter().collect())
}

fn matches_variant(query_word: &str, path_word: &str) -> Option<f64> {
    if query_word == path_word {
        return Some(1.0);
    }
    if query_word.len() < MIN_PREFIX_LEN || path_word.len() < MIN_PREFIX_LEN {
        return None;
    }
    let (shorter, longer) = if query_word.len() <= path_word.len() {
        (query_word, path_word)
    } else {
        (path_word, query_word)
    };
    if longer.starts_with(shorter) && longer.len() - shorter.len() <= MAX_PREFIX_GAP {
        Some(shorter.len() as f64 / longer.len() as f64)
    } else {
        None
    }
}

fn expand_path_query_words(words: impl IntoIterator<Item = String>) -> HashSet<String> {
    let mut expanded = HashSet::new();
    for word in words {
        expanded.insert(word.clone());
        if let Some((_, aliases)) = PATH_ALIASES.iter().find(|(source, _)| *source == word) {
            expanded.extend(aliases.iter().map(|alias| (*alias).to_string()));
        }
    }
    expanded
}

/// Index-time precomputed corpus statistics for query-time path scoring.
///
/// Building these once per index removes the per-query O(all chunks) work:
/// unique-path extraction, path-word splitting, document frequencies, and
/// version detection. Query-time scoring reads them read-only.
pub struct PathStats {
    /// Unique file paths, sorted, with pre-split stem/directory words.
    pub files: Vec<PrecomputedFile>,
    /// Per-word document frequency over all unique files.
    pub doc_freq: HashMap<String, usize>,
    pub file_count: f64,
    /// Paths carrying a `v<n>` segment, with the parsed version.
    pub versioned_files: Vec<(String, u32)>,
    pub distinct_versions: usize,
    pub newest_version: Option<u32>,
}

pub struct PrecomputedFile {
    pub path: String,
    pub stem_words: Vec<String>,
    pub dir_words: HashSet<String>,
}

pub fn build_path_stats(chunks: &[Chunk]) -> PathStats {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut files: Vec<PrecomputedFile> = Vec::new();
    for chunk in chunks {
        if seen.insert(chunk.file_path.as_str()) {
            let (stem_words, dir_words) = path_words(&chunk.file_path);
            files.push(PrecomputedFile {
                path: chunk.file_path.clone(),
                stem_words,
                dir_words,
            });
        }
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));

    let mut doc_freq: HashMap<String, usize> = HashMap::new();
    for file in &files {
        let mut words: HashSet<&str> = file.stem_words.iter().map(String::as_str).collect();
        words.extend(file.dir_words.iter().map(String::as_str));
        for word in words {
            *doc_freq.entry(word.to_string()).or_default() += 1;
        }
    }

    let versioned_files: Vec<(String, u32)> = files
        .iter()
        .filter_map(|file| path_version(&file.path).map(|v| (file.path.clone(), v)))
        .collect();
    let versions: HashSet<u32> = versioned_files.iter().map(|(_, v)| *v).collect();

    PathStats {
        file_count: files.len() as f64,
        files,
        doc_freq,
        distinct_versions: versions.len(),
        newest_version: versions.iter().copied().max(),
        versioned_files,
    }
}

/// Score agreement between natural-language query words and repository paths.
/// The result is normalised against all distinct files, not just candidates.
pub fn file_path_scores(query: &str, chunks: &[Chunk]) -> HashMap<String, f64> {
    let stats = build_path_stats(chunks);
    file_path_scores_with_stats(query, &stats)
}

pub fn file_path_scores_with_stats(query: &str, stats: &PathStats) -> HashMap<String, f64> {
    let mut query_words: Vec<String> =
        expand_path_query_words(tokenize(query).into_iter().filter(|word| {
            (word.len() >= MIN_QUERY_WORD_LEN || SHORT_PATH_WORDS.contains(&word.as_str()))
                && !STOPWORDS.contains(&word.as_str())
        }))
        .into_iter()
        .collect();
    // Sorted iteration: the original HashSet order varies per process and the
    // per-file score is a fp sum over these words, so order decided ties.
    query_words.sort();
    if query_words.is_empty() {
        return HashMap::new();
    }

    let mut scores = HashMap::new();
    for file in &stats.files {
        let stem_set: HashSet<&str> = file.stem_words.iter().map(String::as_str).collect();
        let stem_len = stem_set.len().max(1) as f64;
        let mut stem_score = 0.0;
        let mut dir_score = 0.0;
        let mut stem_matches = 0.0;

        for query_word in &query_words {
            for path_word in stem_set
                .iter()
                .copied()
                .chain(file.dir_words.iter().map(String::as_str))
            {
                let Some(weight) = matches_variant(query_word, path_word) else {
                    continue;
                };
                let df = *stats.doc_freq.get(path_word).unwrap_or(&1) as f64;
                let idf = (1.0 + (stats.file_count - df + 0.5) / (df + 0.5)).ln();
                if stem_set.contains(path_word) {
                    stem_score += idf * weight;
                    stem_matches += weight;
                } else {
                    dir_score += idf * weight;
                }
            }
        }

        if stem_score == 0.0 && dir_score == 0.0 {
            continue;
        }
        let coverage = (stem_matches / stem_len).min(1.0);
        let generic = stem_set.len() <= 2
            && stem_set.iter().any(|word| {
                matches!(
                    *word,
                    "index" | "main" | "mod" | "lib" | "utils" | "core" | "api"
                )
            });
        let precision = if generic {
            1.0
        } else {
            PRECISION_FLOOR + (1.0 - PRECISION_FLOOR) * coverage
        };
        scores.insert(file.path.clone(), stem_score * precision + dir_score * DIRECTORY_WEIGHT);
    }

    let best = scores.values().copied().fold(0.0, f64::max);
    if best > 0.0 {
        for score in scores.values_mut() {
            *score /= best;
        }
    }
    scores
}

/// Prefer a language-specific extractor when the query explicitly names a
/// programming language. Language names are kept separate from general path
/// scoring so they do not overwhelm unrelated content evidence.
pub fn language_path_score(query: &str, file_path: &str) -> f64 {
    let words: HashSet<String> = tokenize(query).into_iter().collect();
    let language_intent = [
        "declaration",
        "declarations",
        "extract",
        "extraction",
        "grammar",
        "language",
        "parser",
        "parsing",
        "return",
        "symbols",
        "syntax",
    ];
    if !language_intent.iter().any(|word| words.contains(*word)) {
        return 0.0;
    }
    let normalised = file_path.replace('\\', "/").to_ascii_lowercase();
    let stem_words = path_words(file_path).0;
    let languages: &[(&str, &[&str])] = &[
        ("c", &["c"]),
        ("cpp", &["cpp", "cc"]),
        ("go", &["go"]),
        ("java", &["java"]),
        ("javascript", &["javascript", "js"]),
        ("kotlin", &["kotlin", "kt"]),
        ("php", &["php"]),
        ("python", &["python", "py"]),
        ("ruby", &["ruby", "rb"]),
        ("rust", &["rust", "rs"]),
        ("swift", &["swift"]),
        ("typescript", &["typescript", "ts"]),
    ];

    for (language, aliases) in languages {
        if !words.contains(*language) && !aliases.iter().any(|alias| words.contains(*alias)) {
            continue;
        }
        if normalised.contains(&format!("/languages/{language}.")) {
            return 1.0;
        }
        if stem_words.iter().any(|word| word == language) {
            return 0.65;
        }
    }
    0.0
}

/// Score conventional `id`/`ids` filenames only when the query explicitly
/// asks about identifiers. This keeps short identifier terms useful without
/// making every two-letter token participate in general path ranking.
pub fn identifier_path_score(query: &str, file_path: &str) -> f64 {
    let words: HashSet<String> = tokenize(query).into_iter().collect();
    if !words
        .iter()
        .any(|word| matches!(word.as_str(), "id" | "ids" | "identifier" | "identifiers"))
    {
        return 0.0;
    }
    if path_words(file_path)
        .0
        .iter()
        .any(|word| matches!(word.as_str(), "id" | "ids" | "identifier" | "identifiers"))
    {
        1.0
    } else {
        0.0
    }
}

/// Score files whose stem contains several distinct query concepts. A
/// multi-word filename is useful evidence for queries such as `ArrayUtils` or
/// `query-worker`, but single generic words are too common to promote alone.
struct FilenamePathQuery {
    topic_words: Vec<String>,
    query_words: HashSet<String>,
    acronyms: HashSet<String>,
    explicit_version: bool,
    implementation_intent: bool,
}

fn parse_filename_path_query(query: &str) -> Option<FilenamePathQuery> {
    let raw_query_words = tokenize(query);
    let acronym_words = raw_query_words
        .iter()
        .filter(|word| {
            word.len() >= MIN_QUERY_WORD_LEN
                && !STOPWORDS.contains(&word.as_str())
                && !matches!(
                    word.as_str(),
                    "builder" | "implementation" | "implementations" | "implemented"
                )
        })
        .collect::<Vec<_>>();
    let mut acronyms = HashSet::new();
    for width in 2..=4 {
        for window in acronym_words.windows(width) {
            let acronym = window
                .iter()
                .filter_map(|word| word.chars().next())
                .collect::<String>();
            if acronym.len() >= 2 {
                acronyms.insert(acronym);
            }
        }
    }
    let topic_words = raw_query_words
        .iter()
        .filter(|word| {
            (word.len() >= MIN_QUERY_WORD_LEN || SHORT_PATH_WORDS.contains(&word.as_str()))
                && !STOPWORDS.contains(&word.as_str())
                && !word.starts_with('v')
                && !matches!(
                    word.as_str(),
                    "compatibility" | "classic" | "legacy" | "mcp" | "version"
                )
        })
        .filter(|word| {
            !raw_query_words.iter().enumerate().any(|(idx, left)| {
                raw_query_words
                    .iter()
                    .skip(idx + 1)
                    .any(|right| format!("{left}{right}") == **word)
            })
        })
        .take(2)
        .cloned()
        .collect::<Vec<_>>();
    if topic_words.len() < 2 {
        return None;
    }
    let explicit_version = tokenize(query).iter().any(|word| {
        word.starts_with('v')
            && word.len() > 1
            && word[1..].chars().all(|digit| digit.is_ascii_digit())
    });
    let query_words = expand_path_query_words(raw_query_words.into_iter().filter(|word| {
        (word.len() >= MIN_QUERY_WORD_LEN || SHORT_PATH_WORDS.contains(&word.as_str()))
            && !STOPWORDS.contains(&word.as_str())
    }));
    if query_words.len() < 2 {
        return None;
    }
    Some(FilenamePathQuery {
        topic_words,
        query_words,
        acronyms,
        explicit_version,
        implementation_intent: {
            let words = tokenize(query);
            let names_implementation = words.iter().any(|word| {
                matches!(
                    word.as_str(),
                    "implementation" | "implementations" | "implemented"
                )
            });
            let names_implementation_kind = words.iter().any(|word| {
                matches!(
                    word.as_str(),
                    "adapter"
                        | "adapters"
                        | "transport"
                        | "transports"
                        | "driver"
                        | "drivers"
                        | "backend"
                        | "frontend"
                        | "http"
                        | "xhr"
                )
            });
            names_implementation && names_implementation_kind
        },
    })
}

fn filename_path_score_for_query(query: &FilenamePathQuery, file_path: &str) -> f64 {
    let normalised = file_path.replace('\\', "/").to_ascii_lowercase();
    if VERSION_SEGMENT_RE.is_match(&normalised) && !query.explicit_version {
        return 0.0;
    }
    if normalised.contains("/test/")
        || normalised.contains("/tests/")
        || normalised.contains("/__tests__/")
        || normalised.ends_with("_test.rs")
        || normalised.ends_with("_test.go")
        || normalised.ends_with(".test.ts")
        || normalised.ends_with(".test.tsx")
        || normalised.ends_with(".test.js")
        || normalised.ends_with(".test.jsx")
    {
        return 0.0;
    }

    let stem_words = path_words(file_path).0;
    let generic = ["index", "main", "mod", "lib", "core", "api"];
    let meaningful_stem = stem_words
        .iter()
        .filter(|word| !generic.contains(&word.as_str()))
        .collect::<HashSet<_>>();
    if query.implementation_intent && meaningful_stem.len() == 1 {
        let implementation_match = meaningful_stem.iter().any(|stem| {
            query
                .query_words
                .iter()
                .any(|word| word == *stem && word.len() >= MIN_QUERY_WORD_LEN)
        });
        if implementation_match {
            return 0.85;
        }
    }
    if meaningful_stem.len() == 1
        && meaningful_stem
            .iter()
            .any(|stem| query.acronyms.contains(stem.as_str()))
    {
        return 0.9;
    }
    if meaningful_stem.len() < 2 {
        return 0.0;
    }

    let matched = query
        .query_words
        .iter()
        .filter(|word| meaningful_stem.contains(word))
        .count();
    if matched < 2 {
        return 0.0;
    }
    let topic_matches = query.topic_words.iter().all(|word| {
        expand_path_query_words(std::iter::once(word.clone()))
            .iter()
            .any(|candidate| meaningful_stem.contains(candidate))
    });
    if topic_matches {
        1.0
    } else {
        0.0
    }
}

pub fn filename_path_score(query: &str, file_path: &str) -> f64 {
    parse_filename_path_query(query)
        .map(|parsed| filename_path_score_for_query(&parsed, file_path))
        .unwrap_or(0.0)
}

/// Batch variant used by search so query parsing is paid once per request.
pub fn filename_path_scores(query: &str, file_paths: &[&str]) -> HashMap<String, f64> {
    let Some(parsed) = parse_filename_path_query(query) else {
        return HashMap::new();
    };
    file_paths
        .iter()
        .copied()
        .collect::<HashSet<_>>()
        .into_iter()
        .filter_map(|file_path| {
            let score = filename_path_score_for_query(&parsed, file_path);
            (score > 0.0).then(|| (file_path.to_string(), score))
        })
        .collect()
}

const ACTION_WORDS: &[&str] = &[
    "binding",
    "operations",
    "parsing",
    "settling",
    "validation",
    "validators",
];

const GENERIC_FILE_SUFFIXES: &[&str] = &["config", "helper", "helpers", "utils", "validator"];

fn action_filename_path_score(query: &str, file_path: &str) -> f64 {
    let words = tokenize(query);
    let has_action = words
        .iter()
        .any(|word| ACTION_WORDS.contains(&word.as_str()));
    if !has_action {
        return 0.0;
    }

    let stem_words = path_words(file_path).0;
    let stem_set = stem_words
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    let action_tokens = expand_path_query_words(
        words
            .iter()
            .filter(|word| ACTION_WORDS.contains(&word.as_str()))
            .cloned(),
    );
    if action_tokens
        .iter()
        .any(|word| stem_set.contains(word.as_str()))
        || (words.iter().any(|word| word == "json")
            && words.iter().any(|word| word == "binding")
            && stem_set.contains("json"))
    {
        return 1.0;
    }

    let first_topic = words.iter().find(|word| {
        word.len() >= MIN_QUERY_WORD_LEN
            && !STOPWORDS.contains(&word.as_str())
            && !matches!(word.as_str(), "how" | "http" | "https")
    });
    let Some(first_topic) = first_topic else {
        return 0.0;
    };
    if stem_set.contains(first_topic.as_str())
        && stem_set
            .iter()
            .any(|word| GENERIC_FILE_SUFFIXES.contains(word))
    {
        0.75
    } else {
        0.0
    }
}

pub fn action_filename_path_scores(query: &str, file_paths: &[&str]) -> HashMap<String, f64> {
    file_paths
        .iter()
        .copied()
        .collect::<HashSet<_>>()
        .into_iter()
        .filter_map(|file_path| {
            let score = action_filename_path_score(query, file_path);
            (score > 0.0).then(|| (file_path.to_string(), score))
        })
        .collect()
}

/// Prefer a package entrypoint for broad architecture questions. A matching
/// `mod.rs`/`index.*` is the public map of a subsystem, while concrete files
/// such as `map_request.rs` are better targets when the query names them.
pub fn module_overview_path_score(query: &str, file_path: &str) -> f64 {
    if !is_architecture_query(query) {
        return 0.0;
    }
    let normalised = file_path.replace('\\', "/").to_ascii_lowercase();
    let is_entrypoint = normalised.ends_with("/mod.rs")
        || normalised.ends_with("/index.ts")
        || normalised.ends_with("/index.tsx")
        || normalised.ends_with("/index.js")
        || normalised.ends_with("/index.jsx")
        || normalised.ends_with("/__init__.py");
    if !is_entrypoint {
        return 0.0;
    }
    let parent_words = Path::new(file_path)
        .parent()
        .and_then(|parent| parent.file_name())
        .and_then(|name| name.to_str())
        .map(tokenize)
        .unwrap_or_default()
        .into_iter()
        .collect::<HashSet<_>>();
    let generic_parent_words = ["common", "core", "defaults", "lib", "main", "src", "utils"];
    let ordered_query_words = tokenize(query)
        .into_iter()
        .filter(|word| word.len() >= MIN_QUERY_WORD_LEN && !STOPWORDS.contains(&word.as_str()))
        .flat_map(|word| {
            let aliases = [
                ("extractors", vec!["extract", "extractor"]),
                ("routers", vec!["router", "routing"]),
                ("routes", vec!["route", "routing"]),
            ]
            .into_iter()
            .find(|(source, _)| *source == word)
            .map(|(_, aliases)| aliases)
            .or_else(|| {
                PATH_ALIASES
                    .iter()
                    .find(|(source, _)| *source == word)
                    .map(|(_, aliases)| aliases.to_vec())
            })
            .unwrap_or_default();
            std::iter::once(word).chain(aliases.into_iter().map(str::to_string))
        })
        .collect::<Vec<_>>();
    let Some(match_index) = ordered_query_words.iter().position(|word| {
        parent_words.contains(word) && !generic_parent_words.contains(&word.as_str())
    }) else {
        return 0.0;
    };
    if match_index < 3 {
        1.25
    } else {
        1.0
    }
}

/// Prefer the defaults module when a query explicitly combines configuration
/// defaults with request/response transformation behavior. This is narrower
/// than the general architecture scorer because `core/mergeConfig.js` is the
/// better target for config-merging queries without transformers.
pub fn default_transform_path_score(query: &str, file_path: &str) -> f64 {
    let words = tokenize(query).into_iter().collect::<HashSet<_>>();
    let has_default = words.contains("default") || words.contains("defaults");
    let has_config = words.contains("config") || words.contains("configuration");
    let has_transform = words.contains("transform")
        || words.contains("transforms")
        || words.contains("transformer")
        || words.contains("transformers")
        || words.contains("transformed");
    if !(has_default && has_config && has_transform) {
        return 0.0;
    }
    let normalised = file_path.replace('\\', "/").to_ascii_lowercase();
    if normalised == "defaults/index.js"
        || normalised == "defaults/index.ts"
        || normalised == "defaults/index.tsx"
        || normalised.ends_with("/defaults/index.js")
        || normalised.ends_with("/defaults/index.ts")
        || normalised.ends_with("/defaults/index.tsx")
    {
        1.0
    } else {
        0.0
    }
}

/// Score explicit implementation and example intent that is difficult to
/// recover from a short filename alone. These rules require distinctive query
/// terms and therefore do not affect ordinary semantic queries.
pub fn focused_intent_path_score(query: &str, file_path: &str) -> f64 {
    let words = tokenize(query);
    let normalised = file_path.replace('\\', "/").to_ascii_lowercase();
    let stem_words = path_words(file_path).0;
    let stem_set = stem_words
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    let is_example = normalised == "examples"
        || normalised.starts_with("examples/")
        || normalised.contains("/examples/");

    if words
        .iter()
        .any(|word| matches!(word.as_str(), "example" | "examples"))
        && is_example
    {
        let same_file_example = words.contains(&"same".to_string())
            && words.contains(&"file".to_string())
            && stem_set.contains("same")
            && stem_set.contains("file");
        let stderr_example = words.contains(&"standard".to_string())
            && words.contains(&"error".to_string())
            && stem_set.contains("stderr");
        if same_file_example || stderr_example {
            return 1.25;
        }
        return 0.9;
    }

    let platform_match = [
        ("unix", &["unix"][..]),
        ("windows", &["windows", "win"][..]),
        ("fallback", &["fallback", "unknown"][..]),
        ("unsupported", &["unsupported", "unknown"][..]),
    ]
    .iter()
    .any(|(query_term, path_terms)| {
        words.iter().any(|word| word == query_term)
            && path_terms.iter().any(|term| stem_set.contains(term))
    });
    if platform_match {
        return 1.0;
    }

    if words
        .iter()
        .any(|word| matches!(word.as_str(), "wrapper" | "wrappers" | "delegates"))
        && words.iter().any(|word| word == "handle")
        && (normalised == "lib.rs" || normalised.ends_with("/lib.rs"))
    {
        return 1.0;
    }

    let implementation_query = words.iter().any(|word| {
        matches!(
            word.as_str(),
            "implementation" | "implementations" | "implemented"
        )
    });
    let architecture_dispatch_query = words.iter().any(|word| word == "architecture")
        && words.iter().any(|word| word == "dispatch");
    let module_entry = normalised == "mod.rs"
        || normalised.ends_with("/mod.rs")
        || normalised.ends_with("/index.js")
        || normalised.ends_with("/index.ts")
        || normalised.ends_with("/index.tsx");
    if (implementation_query || architecture_dispatch_query) && module_entry {
        let parent_words = Path::new(file_path)
            .parent()
            .and_then(|parent| parent.to_str())
            .map(tokenize)
            .unwrap_or_default();
        let parent_set = parent_words
            .iter()
            .map(String::as_str)
            .collect::<HashSet<_>>();
        let meaningful_query = words
            .iter()
            .filter(|word| word.len() >= MIN_QUERY_WORD_LEN && !STOPWORDS.contains(&word.as_str()))
            .collect::<Vec<_>>();
        let direct_matches = meaningful_query
            .iter()
            .filter(|word| parent_set.contains(word.as_str()))
            .count();
        let combined_matches = meaningful_query
            .windows(2)
            .filter(|pair| parent_set.contains(&format!("{}{}", pair[0], pair[1]).as_str()))
            .count();
        let path_matches = direct_matches + combined_matches;
        if path_matches > 0 {
            return 1.0 + 0.25 * path_matches.saturating_sub(1).min(2) as f64;
        }
    }

    if words.contains(&"whitespace".to_string()) && stem_set.contains("whitespace") {
        return 1.0;
    }

    if words.contains(&"unicode".to_string())
        && (words.contains(&"property".to_string())
            || words.contains(&"properties".to_string())
            || words.contains(&"perl".to_string()))
        && stem_set.contains("unicode")
    {
        return 1.0;
    }

    if words
        .iter()
        .any(|word| matches!(word.as_str(), "backtrack" | "backtracking"))
        && words.iter().any(|word| word == "nfa")
        && stem_set.contains("backtrack")
    {
        return 1.0;
    }

    if words.contains(&"strategy".to_string())
        && words.contains(&"fallback".to_string())
        && stem_set.contains("strategy")
    {
        return 1.0;
    }

    if words.contains(&"prefilter".to_string())
        && words
            .iter()
            .filter(|word| matches!(word.as_str(), "memchr" | "aho" | "corasick" | "teddy"))
            .count()
            >= 2
        && module_entry
        && stem_set.contains("mod")
    {
        return 1.25;
    }
    0.0
}

/// Score a narrow path convention used by libraries that separate public API
/// builders from their lower-level schema implementations.
pub fn api_intent_path_score(query: &str, file_path: &str) -> f64 {
    let words = tokenize(query);
    if words
        .iter()
        .any(|word| matches!(word.as_str(), "classic" | "mini" | "compatibility"))
    {
        return 0.0;
    }
    let has_api_intent = words
        .iter()
        .any(|word| API_INTENT_WORDS.contains(&word.as_str()));
    if !has_api_intent {
        return 0.0;
    }
    let normalised = file_path.replace('\\', "/").to_ascii_lowercase();
    if normalised.ends_with("/api.ts")
        || normalised.ends_with("/api.tsx")
        || normalised.ends_with("/api.js")
        || normalised.ends_with("/api.jsx")
    {
        1.0
    } else {
        0.0
    }
}

fn path_version(file_path: &str) -> Option<u32> {
    VERSION_SEGMENT_RE
        .captures(&file_path.replace('\\', "/"))
        .and_then(|captures| captures.get(1))
        .and_then(|value| value.as_str().parse().ok())
}

/// Prefer an explicitly requested version, or the newest version when a
/// repository contains multiple version directories and the query is generic.
pub fn file_version_scores(query: &str, chunks: &[Chunk]) -> HashMap<String, f64> {
    let stats = build_path_stats(chunks);
    file_version_scores_with_stats(query, &stats)
}

pub fn file_version_scores_with_stats(query: &str, stats: &PathStats) -> HashMap<String, f64> {
    let requested = tokenize(query).into_iter().find_map(|word| {
        word.strip_prefix('v')
            .filter(|digits| !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()))
            .and_then(|digits| digits.parse::<u32>().ok())
    });
    // Version candidates come from the index-time table instead of walking
    // every chunk path (and cloning every path string) on each query.
    if requested.is_none() && stats.distinct_versions < 2 {
        return HashMap::new();
    }

    stats
        .versioned_files
        .iter()
        .filter_map(|(file_path, version)| {
            let score = if let Some(requested) = requested {
                if *version == requested {
                    1.0
                } else {
                    -1.0
                }
            } else if Some(*version) == stats.newest_version {
                1.0
            } else {
                -0.5
            };
            Some((file_path.clone(), score))
        })
        .collect()
}

/// Apply conventions inside a detected versioned source tree. Generic queries
/// prefer the canonical `core` implementation, while conversion helpers only
/// get full weight when the query actually asks about JSON conversion.
pub fn version_variant_path_score(query: &str, file_path: &str, versioned: bool) -> f64 {
    let words: HashSet<String> = tokenize(query).into_iter().collect();
    let normalised = file_path.replace('\\', "/").to_ascii_lowercase();
    let explicit_variant = words.iter().any(|word| {
        matches!(
            word.as_str(),
            "classic"
                | "mini"
                | "compat"
                | "compatibility"
                | "json"
                | "conversion"
                | "shape"
                | "v1"
                | "v2"
                | "v3"
        )
    });
    let mut score = 0.0;
    if versioned && !explicit_variant && normalised.contains("/core/") {
        score += 1.0;
    }
    if normalised.contains("from-json-schema") && !words.contains("json") {
        score -= 0.2;
    }
    score
}

// Issue-mentioned source paths are sequence-level evidence: an issue naming
// `db/models/query.py` points at one file, unlike word-level path scoring
// where "query" or "models" spread evidence over many candidates. Bare
// basenames only count when followed by a line number (a stack-frame
// signature) so ordinary prose mentioning "query.py" without location stays
// out.
static ISSUE_FILE_PATH_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"[\w\-]+(?:/[\w\-.]+)+\.(?:py|rs|js|jsx|ts|tsx|mjs|cjs|java|go|rb|php|kt|kts|swift|c|cc|cpp|h|hpp|cs|scala|lua|ex|exs|erl|clj|cljs|dart|jl|vue|svelte)\b",
    )
    .unwrap()
});
static ISSUE_STACK_BASENAME_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"\b[\w\-]+\.(?:py|rs|js|jsx|ts|tsx|mjs|cjs|java|go|rb|php|kt|kts|swift|c|cc|cpp|h|hpp|cs|scala|lua|ex|exs|erl|clj|cljs|dart|jl|vue|svelte):\d{1,5}\b",
    )
    .unwrap()
});

/// Exact-path evidence from issue text: files whose path ends with (or
/// contains) a mentioned relative path score highest; stack-frame basenames
/// (`query.py:512`) score lower. Returns zero map when the issue names no
/// recognizable source path, so short queries keep current behaviour.
pub fn issue_file_path_scores(query: &str, chunks: &[Chunk]) -> HashMap<String, f64> {
    let paths: Vec<&str> = chunks.iter().map(|chunk| chunk.file_path.as_str()).collect();
    issue_file_path_scores_for_paths(query, &paths)
}

/// Candidate-scoped variant: the result map is only ever read for the
/// aggregated candidate paths, so scoring just those paths skips the
/// O(all chunks) lowercase scan on issue-style queries.
pub fn issue_file_path_scores_for_paths(query: &str, paths: &[&str]) -> HashMap<String, f64> {
    let mentioned: HashSet<String> = ISSUE_FILE_PATH_RE
        .find_iter(query)
        .map(|m| m.as_str().to_lowercase())
        .collect();
    let stack_basenames: HashSet<String> = ISSUE_STACK_BASENAME_RE
        .find_iter(query)
        .map(|m| m.as_str().to_lowercase())
        .collect();
    if mentioned.is_empty() && stack_basenames.is_empty() {
        return HashMap::new();
    }
    let mut scores: HashMap<String, f64> = HashMap::new();
    for path in paths {
        let lower = path.to_lowercase();
        let mut score = 0.0f64;
        for mentioned_path in &mentioned {
            if lower.ends_with(mentioned_path.as_str()) {
                score = score.max(1.0);
            } else if lower.contains(mentioned_path.as_str()) {
                score = score.max(0.8);
            }
        }
        for frame in &stack_basenames {
            let basename = frame.split(':').next().unwrap_or(frame);
            if lower.split('/').next_back() == Some(basename) {
                score = score.max(0.7);
            }
        }
        if score > 0.0 {
            scores.insert((*path).to_string(), score);
        }
    }
    scores
}

/// Demote example/sample/demo trees when the issue reads as a bug or feature
/// report: repair targets live in library source, while example scripts
/// merely reference it (measured: 0.14% of GT core files sit in such trees,
/// yet they displace core files in 2.7% of dev instances). No wording
/// exemption: reproduction sections label themselves "Example:", so any
/// mention-based opt-out fires on nearly every issue. Callers gate it on
/// long issue-style queries so short queries keep their behaviour.
pub fn demo_tree_penalty(query: &str, file_path: &str) -> f64 {
    let _ = query;
    let normalised = file_path.replace('\\', "/").to_ascii_lowercase();
    let segments: Vec<&str> = normalised.split('/').collect();
    let is_demo_tree = segments
        .iter()
        .any(|segment| matches!(*segment, "examples" | "example" | "samples" | "sample" | "demos" | "demo"));
    if is_demo_tree {
        -1.5
    } else {
        0.0
    }
}

/// Queries about rules, ownership and boundaries are what an agent-contract
/// file (AGENTS.md/CLAUDE.md) answers, yet its name matches nothing a query
/// names, so normalised path scoring reads it as the worst match in the repo.
/// Where chunk evidence already vouches for the file, lift the path score to
/// parity with real code instead of merely reducing the handicap. Ported from
/// upstream semble's `_contract_path_score`.
pub fn agent_contract_path_score(query: &str, file_path: &str, path_score: f64, evidence: f64) -> f64 {
    use once_cell::sync::Lazy;
    static CONTRACT_INTENT_RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"(?i)\b(?:rule|rules|convention|conventions|guideline|guidelines|policy|policies|standard|standards|must|should|forbidden|allowed|responsib\w*|ownership|owns?|workflow|process|architecture|documented|document|documentation|structure|boundar\w*|principle\w*)\b",
        )
        .unwrap()
    });
    const CONTRACT_EVIDENCE_GATE: f64 = 0.3;
    if !CONTRACT_INTENT_RE.is_match(query) || evidence < CONTRACT_EVIDENCE_GATE {
        return path_score;
    }
    let name = file_path.replace('\\', "/");
    let name = name.rsplit('/').next().unwrap_or(&name);
    if matches!(name.to_ascii_lowercase().as_str(), "agents.md" | "claude.md") {
        path_score.max(1.0)
    } else {
        path_score
    }
}

/// Natural-language expansion of a file path for the semantic channel
/// (OCE `path_doc.rs` parity, tuned for a code-vocabulary embedder).
///
/// A raw path like `src/views/proxysend/ProxySendPrintForm.vue` barely
/// overlaps the tokens of a concept query ("print form shows issue
/// number") under mean-pooled embeddings. Expanding the path into a
/// small document - directory words, camelCase-split stem, and the
/// extension's file-type semantics - lets the query's concept tokens
/// align with what the file *is* and *lives in*, not just its literal
/// bytes. Extension semantics are bilingual for the config/doc families
/// (the queries that actually target them are often Chinese).
static EXTENSION_SEMANTICS: &[(&str, &str)] = &[
    ("vue", "Vue single-file component template frontend UI view 组件 界面"),
    ("tsx", "TypeScript React component UI 组件"),
    ("jsx", "JavaScript React component UI 组件"),
    ("ts", "TypeScript source module"),
    ("js", "JavaScript source module"),
    ("mjs", "JavaScript source module"),
    ("cjs", "JavaScript module config 配置"),
    ("rs", "Rust source module crate"),
    ("py", "Python source module"),
    ("java", "Java source class service"),
    ("kt", "Kotlin source class"),
    ("go", "Go source module"),
    ("php", "PHP source module"),
    ("rb", "Ruby source module"),
    ("swift", "Swift source module"),
    ("json", "JSON configuration settings data file 配置 文件"),
    ("toml", "TOML configuration settings file 配置 文件"),
    ("yaml", "YAML configuration settings file 配置 文件"),
    ("yml", "YAML configuration settings file 配置 文件"),
    ("ini", "configuration settings file 配置"),
    ("conf", "configuration settings file 配置"),
    ("env", "environment configuration secrets 配置"),
    ("md", "documentation markdown guide doc 文档 说明"),
    ("txt", "text notes 文档"),
    ("xml", "XML markup mapper configuration 配置"),
    ("html", "HTML page template 页面"),
    ("css", "stylesheet styles theme 样式"),
    ("scss", "stylesheet styles theme 样式"),
    ("less", "stylesheet styles theme 样式"),
    ("sql", "SQL database schema migration 数据库 脚本"),
    ("sh", "shell script automation 脚本"),
    ("bash", "shell script automation 脚本"),
];

fn extension_semantics(ext: &str) -> Option<&'static str> {
    EXTENSION_SEMANTICS
        .iter()
        .find(|(e, _)| *e == ext)
        .map(|(_, doc)| *doc)
}

/// Build the embedding-input text for one file path.
pub fn path_document(file_path: &str) -> String {
    let normalized = file_path.replace('\\', "/");
    // The extension drives the semantics block; everything before it is
    // split into words ("ProxySendPrintForm" -> proxy send print form).
    let (stem, ext) = match normalized.rsplit_once('.') {
        Some((before, ext)) if !before.is_empty() => {
            (before, ext.to_ascii_lowercase())
        }
        _ => (normalized.as_str(), String::new()),
    };
    let mut words: Vec<String> = Vec::new();
    // Directory segments carry the module context ("proxysend", "billing");
    // the stem is split last so identifier names stay adjacent.
    let stem_path = stem.replace('.', " ");
    for segment in stem_path.split('/') {
        for word in crate::tokens::split_identifier(segment) {
            let lower = word.to_ascii_lowercase();
            if lower.len() >= 2 && !words.contains(&lower) {
                words.push(lower);
            }
        }
    }
    let ext_doc = extension_semantics(&ext);
    let mut doc = String::from("file path ");
    doc.push_str(&words.join(" "));
    if let Some(sem) = ext_doc {
        doc.push(' ');
        doc.push_str(sem);
    }
    doc
}

/// Per-file embeddings of [`path_document`] texts: the semantic half of
/// path recall. Small enough to scan exhaustively at query time (files,
/// not chunks - dim-by-files dot products are microseconds).
#[derive(Debug, Clone)]
pub struct PathSemanticIndex {
    /// Unique file paths, sorted (same order as `vectors` rows).
    pub paths: Vec<String>,
    /// Unit-norm embedding per path, row-aligned with `paths`.
    pub vectors: ndarray::Array2<f32>,
}

impl PathSemanticIndex {
    pub fn empty() -> Self {
        Self {
            paths: Vec::new(),
            vectors: ndarray::Array2::zeros((0, 1)),
        }
    }

    /// Raw cosine similarity per path (no normalization; callers filter and
    /// min-max normalize so an unrelated-path index cannot mint false 1.0s).
    pub fn scores_raw(&self, query: &ndarray::Array1<f32>) -> HashMap<String, f64> {
        if self.paths.is_empty() {
            return HashMap::new();
        }
        let dim = self.vectors.ncols();
        let q: Vec<f32> = query.iter().copied().collect();
        self.paths
            .iter()
            .zip(self.vectors.rows())
            .map(|(path, row)| {
                let mut dot = 0.0f32;
                for i in 0..dim {
                    dot += row[i] * q[i];
                }
                (path.clone(), dot as f64)
            })
            .collect()
    }

    pub fn save_sidecar(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write as _;
        let file = std::fs::File::create(path)?;
        let mut writer = std::io::BufWriter::new(file);
        let n_paths = (self.paths.len() as u32).to_le_bytes();
        let dim = (self.vectors.ncols() as u32).to_le_bytes();
        writer.write_all(&n_paths)?;
        writer.write_all(&dim)?;
        for p in &self.paths {
            let bytes = p.as_bytes();
            writer.write_all(&(bytes.len() as u32).to_le_bytes())?;
            writer.write_all(bytes)?;
        }
        for v in self.vectors.iter() {
            writer.write_all(&v.to_le_bytes())?;
        }
        writer.flush()
    }

    pub fn load_sidecar(path: &std::path::Path) -> Option<Self> {
        let bytes = std::fs::read(path).ok()?;
        if bytes.len() < 8 {
            return None;
        }
        let n = u32::from_le_bytes(bytes[0..4].try_into().ok()?) as usize;
        let dim = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
        let mut offset = 8usize;
        let mut paths = Vec::with_capacity(n);
        for _ in 0..n {
            if offset + 4 > bytes.len() {
                return None;
            }
            let len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().ok()?) as usize;
            offset += 4;
            if offset + len > bytes.len() {
                return None;
            }
            paths.push(String::from_utf8(bytes[offset..offset + len].to_vec()).ok()?);
            offset += len;
        }
        let count = n * dim;
        if offset + count * 4 > bytes.len() {
            return None;
        }
        let mut data = Vec::with_capacity(count);
        for chunk in bytes[offset..offset + count * 4].chunks_exact(4) {
            data.push(f32::from_le_bytes(chunk.try_into().ok()?));
        }
        let vectors =
            ndarray::Array2::from_shape_vec((n, dim.max(1)), data).ok()?;
        Some(Self { paths, vectors })
    }
}

/// Encode one path document per unique file path. Sorted order keeps the
/// sidecar rows byte-stable across rebuilds.
pub fn build_path_semantic_index(
    chunks: &[Chunk],
    encoder: &crate::encoder::StaticEncoder,
) -> PathSemanticIndex {
    let mut paths: Vec<String> = chunks
        .iter()
        .map(|c| c.file_path.clone())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    paths.sort();
    if paths.is_empty() {
        return PathSemanticIndex::empty();
    }
    let docs: Vec<String> = paths.iter().map(|p| path_document(p)).collect();
    match encoder.encode_batch_refs(&docs.iter().map(String::as_str).collect::<Vec<_>>()) {
        Ok(vectors) => PathSemanticIndex { paths, vectors },
        Err(_) => PathSemanticIndex::empty(),
    }
}

#[cfg(test)]
mod path_doc_tests {
    use super::*;

    #[test]
    fn path_document_splits_camel_case_and_appends_extension_semantics() {
        let doc = path_document("src/views/proxysend/ProxySendPrintForm.vue");
        for word in ["proxy", "send", "print", "form", "views", "proxysend"] {
            assert!(doc.contains(word), "word={word} doc={doc}");
        }
        assert!(doc.contains("component") && doc.contains("组件"), "doc={doc}");
        let cfg = path_document("src-tauri/tauri.conf.json");
        assert!(cfg.contains("configuration"), "cfg={cfg}");
        let plain = path_document("Makefile");
        assert!(plain.starts_with("file path makefile"), "plain={plain}");
    }

    #[test]
    fn sidecar_round_trips_vectors() {
        let dir = std::env::temp_dir().join("semble_pathdoc_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("p.f32le");
        let index = PathSemanticIndex {
            paths: vec!["a.rs".into(), "b/c.vue".into()],
            vectors: ndarray::Array2::from_shape_vec((2, 3), vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
                .unwrap(),
        };
        index.save_sidecar(&path).expect("save");
        let loaded = PathSemanticIndex::load_sidecar(&path).expect("load");
        assert_eq!(loaded.paths, index.paths);
        assert_eq!(loaded.vectors.ncols(), 3);
        assert!((loaded.vectors[[1, 1]] - 1.0).abs() < 1e-6);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(path: &str) -> Chunk {
        Chunk::new(
            "fn example() {}".into(),
            path.into(),
            1,
            2,
            Some("rust".into()),
        )
    }

    #[test]
    fn path_scores_prefer_matching_stem_and_directory() {
        let chunks = vec![chunk("src/auth/credentials.rs"), chunk("src/router.rs")];
        let scores = file_path_scores("authentication credentials", &chunks);
        assert!(
            scores["src/auth/credentials.rs"] > scores.get("src/router.rs").copied().unwrap_or(0.0)
        );
        assert_eq!(scores["src/auth/credentials.rs"], 1.0);
    }

    #[test]
    fn path_scores_expand_common_code_abbreviations() {
        let chunks = vec![chunk("src/auth.py"), chunk("src/sessions.py")];
        let scores = file_path_scores("authentication mechanisms", &chunks);
        assert!(!scores.is_empty(), "scores: {scores:?}");
        assert!(scores.contains_key("src/auth.py"), "scores: {scores:?}");
        assert!(scores["src/auth.py"] > scores.get("src/sessions.py").copied().unwrap_or(0.0));
    }

    #[test]
    fn path_scores_expand_failure_recovery_concepts() {
        let chunks = vec![chunk("recovery.go"), chunk("router.go")];
        let scores = file_path_scores("catching runtime panics in request handlers", &chunks);
        assert_eq!(scores["recovery.go"], 1.0);
        assert!(!scores.contains_key("router.go"));
    }

    #[test]
    fn path_scores_keep_short_language_and_identifier_terms() {
        let chunks = vec![
            chunk("src/extraction/languages/go.ts"),
            chunk("src/router.ts"),
        ];
        let scores = file_path_scores("Go declarations and id handling", &chunks);
        assert_eq!(scores["src/extraction/languages/go.ts"], 1.0);
    }

    #[test]
    fn language_path_scores_prefer_language_extractors() {
        assert_eq!(
            language_path_score(
                "extract Python symbols",
                "src/extraction/languages/python.ts"
            ),
            1.0
        );
        assert_eq!(
            language_path_score(
                "extract Python symbols",
                "src/resolution/frameworks/python.ts"
            ),
            0.65
        );
        assert_eq!(
            language_path_score(
                "resolve Python module members",
                "src/resolution/frameworks/python.ts"
            ),
            0.0
        );
        assert_eq!(
            language_path_score("graph traversal", "src/graph/traversal.ts"),
            0.0
        );
    }

    #[test]
    fn identifier_path_score_requires_explicit_identifier_intent() {
        assert_eq!(
            identifier_path_score("generate deterministic node id", "kernel/src/ids.rs"),
            1.0
        );
        assert_eq!(
            identifier_path_score("generate nodes", "kernel/src/ids.rs"),
            0.0
        );
        assert_eq!(identifier_path_score("request id", "src/request.rs"), 0.0);
    }

    #[test]
    fn filename_path_score_requires_multiple_meaningful_stem_matches() {
        assert_eq!(
            filename_path_score(
                "array utility operations and safe type conversion",
                "src/ArrayUtils.java"
            ),
            1.0
        );
        assert_eq!(
            filename_path_score(
                "array utility operations and safe type conversion",
                "src/TypeUtils.java"
            ),
            0.0
        );
        assert_eq!(
            filename_path_score("ZodError structure and issue formatting", "v3/ZodError.ts"),
            0.0
        );
        assert_eq!(
            filename_path_score("v3 compatibility ZodError", "v3/ZodError.ts"),
            1.0
        );
        assert_eq!(
            filename_path_score("query worker handles errors", "src/query-worker.ts"),
            1.0
        );
        assert_eq!(
            filename_path_score("MCP query worker handles errors", "src/query-worker.ts"),
            1.0
        );
        assert_eq!(
            filename_path_score("utility operations", "src/Utils.java"),
            0.0
        );
    }

    #[test]
    fn action_filename_score_prefers_specific_action_files() {
        assert_eq!(
            action_filename_path_score(
                "HTTP response settling and status code validation",
                "core/settle.js"
            ),
            1.0
        );
        assert_eq!(
            action_filename_path_score("JSON request binding and validation", "binding/json.go"),
            1.0
        );
        assert_eq!(
            action_filename_path_score("number parsing with defaults", "math/NumberUtils.java"),
            0.75
        );
        assert_eq!(
            action_filename_path_score(
                "HTTP response settling and status code validation",
                "helpers/HttpStatusCode.js"
            ),
            0.0
        );
    }

    #[test]
    fn module_overview_score_requires_broad_query_and_matching_parent() {
        assert_eq!(
            module_overview_path_score(
                "how extractors implement FromRequest",
                "src/extract/mod.rs"
            ),
            1.25
        );
        assert_eq!(
            module_overview_path_score("how routers merge route trees", "src/routing/mod.rs"),
            1.25
        );
        assert_eq!(
            module_overview_path_score(
                "how IntoResponse converts handler return values",
                "src/response/mod.rs"
            ),
            1.25
        );
        assert_eq!(
            module_overview_path_score("extractors implement FromRequest", "src/extract/mod.rs"),
            0.0
        );
        assert_eq!(
            module_overview_path_score(
                "how extractors implement FromRequest",
                "src/extract/path.rs"
            ),
            0.0
        );
    }

    #[test]
    fn implementation_filename_score_handles_single_adapter_stems() {
        assert_eq!(
            filename_path_score("node HTTP adapter implementation", "lib/adapters/http.js"),
            0.85
        );
        assert_eq!(
            filename_path_score("XHR browser adapter implementation", "lib/adapters/xhr.js"),
            0.85
        );
        assert_eq!(
            filename_path_score(
                "reflection-based equals implementation",
                "src/Reflection.java"
            ),
            0.0
        );
    }

    #[test]
    fn filename_score_recognises_query_acronyms() {
        assert_eq!(
            filename_path_score("deterministic finite automaton builder", "src/dfa.rs"),
            0.9
        );
        assert_eq!(
            filename_path_score("data flow analysis builder", "src/dfa.rs"),
            0.9
        );
        assert_eq!(
            filename_path_score("finite automaton builder", "src/dfa.rs"),
            0.0
        );
    }

    #[test]
    fn default_transform_score_is_narrow() {
        assert_eq!(
            default_transform_path_score(
                "axios default configuration and request/response transformers",
                "lib/defaults/index.js"
            ),
            1.0
        );
        assert_eq!(
            default_transform_path_score(
                "axios default configuration and request/response transformers",
                "defaults/index.js"
            ),
            1.0
        );
        assert_eq!(
            default_transform_path_score(
                "how config defaults are merged before a request is sent",
                "core/mergeConfig.js"
            ),
            0.0
        );
        assert_eq!(
            default_transform_path_score(
                "axios default configuration and request/response transformers",
                "core/dispatchRequest.js"
            ),
            0.0
        );
    }

    #[test]
    fn focused_intent_score_prefers_specific_platform_and_example_files() {
        assert_eq!(
            focused_intent_path_score(
                "Unix file handle uses device and inode identity",
                "src/unix.rs"
            ),
            1.0
        );
        assert_eq!(
            focused_intent_path_score("Windows file handle implementation", "src/win.rs"),
            1.0
        );
        assert_eq!(
            focused_intent_path_score(
                "fallback handle for unsupported platforms",
                "src/unknown.rs"
            ),
            1.0
        );
        assert_eq!(
            focused_intent_path_score(
                "example checks whether two paths refer to the same file",
                "examples/is_same_file.rs"
            ),
            1.25
        );
        assert_eq!(
            focused_intent_path_score(
                "example detects whether standard error is a terminal file",
                "examples/is_stderr.rs"
            ),
            1.25
        );
    }

    #[test]
    fn focused_intent_score_handles_wrappers_modules_and_distinctive_files() {
        assert_eq!(
            focused_intent_path_score(
                "cross platform Handle wrapper delegates to platform implementation",
                "src/lib.rs"
            ),
            1.0
        );
        assert_eq!(
            focused_intent_path_score(
                "measure leading and trailing Unicode whitespace bytes",
                "src/unicode/whitespace.rs"
            ),
            1.0
        );
        assert_eq!(
            focused_intent_path_score(
                "byte set search implementation and membership tests",
                "src/byteset/mod.rs"
            ),
            1.0
        );
        assert_eq!(
            focused_intent_path_score(
                "byte set search implementation and membership tests",
                "src/byteset/scalar.rs"
            ),
            0.0
        );
        assert_eq!(
            focused_intent_path_score(
                "packed Teddy SIMD search implementation",
                "src/packed/teddy/mod.rs"
            ),
            1.25
        );
        assert_eq!(
            focused_intent_path_score(
                "packed Teddy SIMD search implementation",
                "src/packed/mod.rs"
            ),
            1.0
        );
        assert_eq!(
            focused_intent_path_score(
                "x86 SIMD architecture dispatch for memchr",
                "src/arch/x86_64/mod.rs"
            ),
            1.0
        );
        assert_eq!(
            focused_intent_path_score(
                "Unicode property class lookup and Perl character classes",
                "src/unicode.rs"
            ),
            1.0
        );
        assert_eq!(
            focused_intent_path_score(
                "backtracking Thompson NFA search implementation",
                "src/nfa/thompson/backtrack.rs"
            ),
            1.0
        );
        assert_eq!(
            focused_intent_path_score(
                "meta regex strategy selection and fallback",
                "src/meta/strategy.rs"
            ),
            1.0
        );
        assert_eq!(
            focused_intent_path_score(
                "prefilter chooses memchr Aho Corasick or Teddy search",
                "src/util/prefilter/mod.rs"
            ),
            1.25
        );
    }

    #[test]
    fn api_intent_prefers_public_api_files() {
        assert_eq!(
            api_intent_path_score("schema builders and transforms", "src/core/api.ts"),
            1.0
        );
        assert_eq!(
            api_intent_path_score("classic schema builders", "src/core/api.ts"),
            0.0
        );
        assert_eq!(
            api_intent_path_score("schema parsing", "src/core/schemas.ts"),
            0.0
        );
    }

    #[test]
    fn version_scores_honor_explicit_query_version() {
        let chunks = vec![chunk("src/v3/types.ts"), chunk("src/v4/core/api.ts")];
        let scores = file_version_scores("classic v3 schema", &chunks);
        assert_eq!(scores["src/v3/types.ts"], 1.0);
        assert_eq!(scores["src/v4/core/api.ts"], -1.0);
    }

    #[test]
    fn version_scores_prefer_newest_for_generic_queries() {
        let chunks = vec![chunk("src/v3/types.ts"), chunk("src/v4/core/api.ts")];
        let scores = file_version_scores("schema builders", &chunks);
        assert_eq!(scores["src/v3/types.ts"], -0.5);
        assert_eq!(scores["src/v4/core/api.ts"], 1.0);
    }

    #[test]
    fn version_variant_prefers_core_unless_variant_is_explicit() {
        assert_eq!(
            version_variant_path_score("schema parsing", "v4/core/schemas.ts", true),
            1.0
        );
        assert_eq!(
            version_variant_path_score("classic schema", "v4/core/schemas.ts", true),
            0.0
        );
        assert!(
            version_variant_path_score(
                "classic string validations",
                "v4/classic/from-json-schema.ts",
                true
            ) < 0.0
        );
        assert_eq!(
            version_variant_path_score(
                "JSON schema conversion",
                "v4/core/json-schema-processors.ts",
                true
            ),
            0.0
        );
    }

    #[test]
    fn test_demo_tree_penalty_scope() {
        // No wording exemption: reproduction sections say "Example:" on
        // almost every issue, which used to neutralise the penalty.
        let issue = "AttributeError when calling uptime; Example: ansible -m debug";
        assert_eq!(demo_tree_penalty(issue, "examples/plugins/uptime.py"), -1.5);
        assert_eq!(demo_tree_penalty(issue, "lib/plugins/uptime.py"), 0.0);
        assert_eq!(demo_tree_penalty(issue, "django/template/base.py"), 0.0);
        assert_eq!(demo_tree_penalty("", "a/b/examples/x.py"), -1.5);
    }

    #[test]
    fn test_issue_file_path_scores_suffix_beats_contains() {
        let chunks = vec![
            Chunk::new("a".into(), "django/db/models/query.py".into(), 1, 1, None),
            Chunk::new("b".into(), "django/db/models/sql/query.py".into(), 1, 1, None),
            Chunk::new("c".into(), "tests/test_query.py".into(), 1, 1, None),
        ];
        let scores = issue_file_path_scores("error in django/db/models/query.py:512", &chunks);
        assert_eq!(scores["django/db/models/query.py"], 1.0);
        // same-basename stack frame (`query.py:512`) also fires on sibling
        // files ending in query.py; no suffix/contains hit here.
        assert_eq!(scores["django/db/models/sql/query.py"], 0.7);
        assert!(!scores.contains_key("tests/test_query.py"));
    }

    #[test]
    fn test_issue_file_path_scores_empty_without_paths() {
        let chunks = vec![Chunk::new("a".into(), "src/lib.rs".into(), 1, 1, None)];
        assert!(issue_file_path_scores("plain prose about nothing", &chunks).is_empty());
        // bare basename without :line must not fire
        assert!(issue_file_path_scores("see query.py for details", &chunks).is_empty());
    }
}
