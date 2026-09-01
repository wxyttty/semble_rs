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
