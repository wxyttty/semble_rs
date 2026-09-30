use std::collections::HashMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Chunk {
    pub content: String,
    pub file_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub language: Option<String>,
    /// Names the chunk declares, read off the syntax tree in source order.
    /// Empty for languages without a grammar or for line-fallback chunks.
    #[serde(default)]
    pub symbols: Vec<String>,
    /// 1-indexed declaration line for each name in `symbols`, parallel to it.
    #[serde(default)]
    pub symbol_lines: Vec<usize>,
    /// Distinct names the chunk invokes, read off the syntax tree.
    #[serde(default)]
    pub calls: Vec<String>,
    /// Types the chunk's declarations extend or implement.
    #[serde(default)]
    pub bases: Vec<String>,
    /// Enclosing scope chain (nearest container first, `>` joined, e.g.
    /// `impl Server > fn handle`). None for top-level declarations and
    /// languages/paths without a grammar. Used by the embedding-input header
    /// so every chunk carries its structural position in the file.
    #[serde(default)]
    pub scope: Option<String>,
}

impl Chunk {
    pub fn new(
        content: String,
        file_path: String,
        start_line: usize,
        end_line: usize,
        language: Option<String>,
    ) -> Self {
        Self {
            content,
            file_path,
            start_line,
            end_line,
            language,
            symbols: Vec::new(),
            symbol_lines: Vec::new(),
            calls: Vec::new(),
            bases: Vec::new(),
            scope: None,
        }
    }

    pub fn location(&self) -> String {
        format!("{}:{}-{}", self.file_path, self.start_line, self.end_line)
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct MatchLine {
    pub line: usize,
    pub content: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SearchResult {
    pub chunk: Chunk,
    pub score: f64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub match_lines: Vec<MatchLine>,
    /// Retrieval channels that fired for this hit, zg-style: `"fts"`,
    /// `"vector"`, or `"fts+vector"`. None for single-channel paths that
    /// never ran the fusion (e.g. find_related) — absence is the signal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channels: Option<String>,
    /// One-hop structural expansion appended after the query-ranked picks
    /// (a referenced definition, an implementation of a referenced trait, or
    /// a cross-file caller): not a query match itself, it completes the call
    /// chain. Sits at the tail so budget consumers can drop it freely.
    #[serde(default, skip_serializing_if = "is_false")]
    pub expansion: bool,
}

/// `skip_serializing_if` helper: expansion defaults to false and absence is
/// the signal, same contract as `channels`.
fn is_false(flag: &bool) -> bool {
    !*flag
}

/// A symbol the selected context references and the corpus defines, but whose
/// definition did not fit the output — a grep lead for the calling agent
/// (BCE `related_symbols` parity).
#[derive(Debug, Clone, serde::Serialize)]
pub struct RelatedSymbol {
    pub name: String,
    pub path: String,
    pub line: usize,
}

/// Full search response: ranked hits plus the set-level context the caller
/// needs to interpret them (grep leads, weak-match and broad-mode flags).
/// `weak_match` states that the head matches are weak — the sought
/// functionality may live in another repository; `broad` marks an
/// exploratory-query rendering (skeletonized excerpts, wider file coverage).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct SearchOutput {
    pub results: Vec<SearchResult>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub related_symbols: Vec<RelatedSymbol>,
    #[serde(skip_serializing_if = "is_false")]
    pub weak_match: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub broad: bool,
    /// IDF-weighted query coverage of the top results (ownmem-style): how
    /// much of the query the returned window actually explains. None when
    /// not measurable (no scorable tokens). A low coverage with non-empty
    /// results is the abstention signal a confidence score cannot provide.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage: Option<f64>,
}

impl SearchOutput {
    pub fn from_results(results: Vec<SearchResult>) -> Self {
        Self {
            results,
            ..Default::default()
        }
    }
}

/// Whether the index behind a result set could have seen the current tree.
/// A ranked miss is only evidence of absence when this says `Fresh`, so every
/// search response carries it (zg reports freshness on the first line of the
/// tool output for exactly this reason).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Freshness {
    /// Stamps were verified against the tree this call - either a warm hit
    /// with no drift, or a refresh/rebuild that repaired it.
    #[default]
    Fresh,
    /// Served from a warm cache whose stamp check is throttled (MCP keeps one
    /// index alive across agent calls): edits inside the window are not
    /// reflected. A repeat call with a forced re-check resolves it.
    PossiblyStale,
    /// This source has no live stamp to re-check - an MCP git-URL clone stays
    /// as first fetched for the server's lifetime.
    Unverified,
}

impl Freshness {
    pub fn as_str(self) -> &'static str {
        match self {
            Freshness::Fresh => "fresh",
            Freshness::PossiblyStale => "possibly_stale",
            Freshness::Unverified => "unverified",
        }
    }
}

/// Files the walker admitted but the indexer refused to read (size cap).
/// Reported next to freshness so an empty result set can be told apart from a
/// file that was never indexed.
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct SkippedFiles {
    pub count: usize,
    /// Largest refused file, so the caller can judge whether it matters.
    pub max_bytes: u64,
}

impl SkippedFiles {
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallType {
    Search,
    FindRelated,
}

impl fmt::Display for CallType {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            CallType::Search => write!(f, "search"),
            CallType::FindRelated => write!(f, "find_related"),
        }
    }
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct IndexStats {
    pub indexed_files: usize,
    pub total_chunks: usize,
    pub languages: HashMap<String, usize>,
}
