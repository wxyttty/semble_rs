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

/// The outcome of a chunk lookup with nearest-fallback resolution.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkResolution<'a> {
    /// The resolved chunk, either containing the line exactly (local) or
    /// the nearest chunk in the same file.
    pub chunk: &'a Chunk,
    /// Whether `line` lies strictly inside the resolved chunk's range.
    pub exact: bool,
}

/// Resolves a chunk for a file path and line with a nearest-chunk fallback.
///
/// First attempts the exact [`resolve_chunk`] hit. If the file has indexed
/// chunks but none contain `line` (chunk boundaries leave gaps, or the line
/// is past the last chunk), returns the chunk whose range is closest to
/// `line`. Doc-comment-only chunks are excluded from the fallback; on equal
/// distance a chunk that declares a symbol wins, and the later chunk breaks
/// remaining ties (callers usually anchor on declarations, which follow
/// their doc comments). Returns `None` only if the file has no non-trivial
/// chunks in the index at all.
pub fn resolve_chunk_detailed<'a>(
    chunks: &'a [Chunk],
    file_path: &str,
    line: usize,
) -> Option<ChunkResolution<'a>> {
    if let Some(chunk) = resolve_chunk(chunks, file_path, line) {
        // Doc-comment-only shells are not anchor targets: even a line that
        // falls inside them should resolve to the declaration that follows.
        if !is_trivial_doc_chunk(chunk) {
            let exact = chunk.start_line <= line && chunk.end_line > line;
            return Some(ChunkResolution { chunk, exact });
        }
    }

    // Exact miss: scan only the same file's chunks, excluding doc-comment
    // shells, and take the nearest by line distance. Ties prefer a chunk
    // that declares a symbol (agents anchor on declarations), and among
    // equal-distance declarations the later chunk wins (it follows the doc).
    let mut best: Option<(&Chunk, usize)> = None; // (chunk, distance)
    let mut best_decl: Option<(&Chunk, usize)> = None; // symbol-declaring tie-break
    for chunk in chunks {
        if chunk.file_path != file_path || is_trivial_doc_chunk(chunk) {
            continue;
        }
        let dist = if line < chunk.start_line {
            chunk.start_line - line
        } else if line > chunk.end_line {
            line - chunk.end_line
        } else {
            0
        };
        let declares = !chunk.symbols.is_empty();
        let better = best
            .as_ref()
            .is_none_or(|(_, bd)| dist < *bd || (dist == *bd && declares));
        if better {
            best = Some((chunk, dist));
        }
        if declares
            && best_decl
                .as_ref()
                .is_none_or(|(_, bd)| *bd >= dist)
        {
            best_decl = Some((chunk, dist));
        }
    }

    let (chunk, _) = best_decl.or(best)?;
    Some(ChunkResolution { chunk, exact: false })
}

/// A chunk that is purely a doc-comment / header shell with no code.
///
/// Chunk boundaries can isolate a leading `///` block or a license header into
/// its own chunk. Anchoring a symbol lookup on such a chunk returns the wrong
/// unit, so nearest-fallback skips them. The heuristic is conservative: a
/// chunk is trivial only when every non-empty line is a comment line or the
/// chunk declares no symbol and its content is dominated by comment text.
pub fn is_trivial_doc_chunk(chunk: &Chunk) -> bool {
    if !chunk.symbols.is_empty() {
        return false;
    }
    let mut saw_code = false;
    for line in chunk.content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let is_comment = trimmed.starts_with("///")
            || trimmed.starts_with("//!")
            || trimmed.starts_with("//")
            || trimmed.starts_with("/*")
            || trimmed.starts_with("*")
            || trimmed.starts_with("#")
            || trimmed.starts_with("--");
        if !is_comment {
            saw_code = true;
            break;
        }
    }
    !saw_code
}

/// Sorted `(start_line, end_line)` list of a file's indexed chunks, for
/// actionable "where can I anchor" hints when a lookup misses.
///
/// Chunks are already ordered by file then start_line, so an in-order scan
/// preserves their relative ordering.
pub fn file_chunk_ranges(chunks: &[Chunk], file_path: &str) -> Vec<(usize, usize)> {
    chunks
        .iter()
        .filter(|c| c.file_path == file_path)
        .map(|c| (c.start_line, c.end_line))
        .collect()
}

pub fn format_results(header: &str, results: &[SearchResult]) -> String {
    let mut lines = vec![header.to_string(), String::new()];
    for (i, r) in results.iter().enumerate() {
        lines.push(format!(
            "## {}. {}  [score={:.3}]{}",
            i + 1,
            r.chunk.location(),
            r.score,
            match (&r.channels, r.chunk.symbols.first()) {
                (Some(c), _) => format!(" [matchedBy={c}]"),
                (None, _) => String::new(),
            }
        ));
        // zg-style symbol summary: scope chain + declared names when present.
        if !r.chunk.symbols.is_empty() {
            let names: Vec<&str> = r.chunk.symbols.iter().take(2).map(|s| s.as_str()).collect();
            let scope = r
                .chunk
                .scope
                .as_deref()
                .map(|s| format!("{s} > "))
                .unwrap_or_default();
            lines.push(format!("  symbol: {}{}", scope, names.join(", ")));
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Chunk;

    fn chunk(file_path: &str, start: usize, end: usize) -> Chunk {
        Chunk::new("fn x() {}\n".to_string(), file_path.to_string(), start, end, Some("rust".to_string()))
    }

    fn chunky(file_path: &str, start: usize, end: usize, content: &str, syms: &[&str]) -> Chunk {
        let mut c = Chunk::new(content.to_string(), file_path.to_string(), start, end, Some("rust".to_string()));
        c.symbols = syms.iter().map(|s| s.to_string()).collect();
        c
    }

    #[test]
    fn exact_hit_inside_chunk_offset() {
        let chunks = vec![chunk("a.rs", 10, 40), chunk("a.rs", 45, 80)];
        let r = resolve_chunk_detailed(&chunks, "a.rs", 50).unwrap();
        assert!(r.exact);
        assert_eq!(r.chunk.start_line, 45);
    }

    #[test]
    fn gap_between_chunks_falls_back_to_nearest() {
        let chunks = vec![chunk("a.rs", 10, 40), chunk("a.rs", 45, 80)];
        // line 42 sits in the 40-45 gap: nearest is chunk 0 (dist 2) vs chunk 1 (dist 3).
        let r = resolve_chunk_detailed(&chunks, "a.rs", 42).unwrap();
        assert!(!r.exact);
        assert_eq!(r.chunk.start_line, 10);
    }

    #[test]
    fn fallback_skips_doc_comment_only_chunk() {
        let doc = chunky("a.rs", 1, 5, "/// docs\n", &[]);
        let decl = chunky("a.rs", 6, 30, "pub fn x() {}", &["x"]);
        let chunks = vec![doc, decl];
        // Anchor line 3 (inside doc chunk): should fall to the declaration.
        let r = resolve_chunk_detailed(&chunks, "a.rs", 3).unwrap();
        assert!(!r.exact);
        assert_eq!(r.chunk.start_line, 6);
    }

    #[test]
    fn tie_prefers_declaration_chunk() {
        let decl = chunky("a.rs", 10, 40, "struct X {}", &["X"]);
        let doc = chunky("a.rs", 41, 60, "// comment", &[]);
        let chunks = vec![decl, doc];
        // line 42 is inside doc (dist 0), but doc is trivial; falls to decl.
        let r = resolve_chunk_detailed(&chunks, "a.rs", 42).unwrap();
        assert_eq!(r.chunk.start_line, 10);
    }

    #[test]
    fn returns_none_when_all_chunks_trivial() {
        let doc = chunky("a.rs", 1, 5, "/// docs\n", &[]);
        let chunks = vec![doc];
        assert!(resolve_chunk_detailed(&chunks, "a.rs", 3).is_none());
    }

    #[test]
    fn file_chunk_ranges_lists_sorted_spans() {
        let chunks = vec![chunk("a.rs", 10, 40), chunk("a.rs", 45, 80), chunk("b.rs", 1, 5)];
        let ranges = file_chunk_ranges(&chunks, "a.rs");
        assert_eq!(ranges, vec![(10, 40), (45, 80)]);
    }
}
