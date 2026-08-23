use once_cell::sync::Lazy;
use regex::Regex;

use crate::types::{Chunk, SearchResult};

static SCP_GIT_URL_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"^[\w.-]+@[\w.-]+:").unwrap());

const GIT_URL_SCHEMES: &[&str] = &[
    "https://",
    "http://",
    "ssh://",
    "git://",
    "git+ssh://",
    "file://",
];

pub fn is_git_url(path: &str) -> bool {
    if GIT_URL_SCHEMES.iter().any(|s| path.starts_with(s)) {
        return true;
    }
    if let Some(mat) = SCP_GIT_URL_RE.find(path) {
        let rest = &path[mat.end()..];
        return !rest.starts_with('/');
    }
    false
}

pub fn resolve_chunk<'a>(chunks: &'a [Chunk], file_path: &str, line: usize) -> Option<&'a Chunk> {
    let mut fallback = None;
    for chunk in chunks {
        if chunk.file_path == file_path && chunk.start_line <= line && line <= chunk.end_line {
            if line < chunk.end_line {
                return Some(chunk);
            }
            if fallback.is_none() {
                fallback = Some(chunk);
            }
        }
    }
    fallback
}

pub fn format_results(header: &str, results: &[SearchResult]) -> String {
    let mut lines = vec![header.to_string(), String::new()];
    for (i, r) in results.iter().enumerate() {
        lines.push(format!(
            "## {}. {}  [score={:.3}]",
            i + 1,
            r.chunk.location(),
            r.score
        ));
        if !r.match_lines.is_empty() {
            for ml in &r.match_lines {
                lines.push(format!("  L{}: {}", ml.line, ml.content));
            }
        } else {
            lines.push("```".to_string());
            lines.push(r.chunk.content.trim().to_string());
            lines.push("```".to_string());
        }
        lines.push(String::new());
    }
    lines.join("\n")
}

/// Fail fast on a bad repository root before any indexing work starts.
/// Guards against the two classic accidents: a typo'd path, and pointing the
/// tool at a filesystem or home directory root where "index everything" is
/// never what anyone meant. Home can be allowed explicitly with
/// SEMBLE_ALLOW_HOME=1.
pub fn validate_root(path: &std::path::Path) -> Result<(), String> {
    if !path.exists() {
        return Err(format!("path does not exist: {}", path.display()));
    }
    if !path.is_dir() {
        return Err(format!("path is not a directory: {}", path.display()));
    }
    let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    if canonical.parent().is_none() {
        return Err(format!(
            "refusing to index a filesystem root: {}",
            canonical.display()
        ));
    }
    if std::env::var_os("SEMBLE_ALLOW_HOME").is_some_and(|v| v == "1") {
        return Ok(());
    }
    if let Some(home) = dirs::home_dir() {
        if canonical == home {
            return Err(format!(
                "refusing to index the home directory ({}); set SEMBLE_ALLOW_HOME=1 to override",
                canonical.display()
            ));
        }
    }
    Ok(())
}
