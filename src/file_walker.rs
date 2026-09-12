use std::collections::HashSet;
use std::path::{Path, PathBuf};

use ignore::overrides::OverrideBuilder;
use ignore::WalkBuilder;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FileCategory {
    Code,
    Document,
}

/// Which content categories an index should cover. `All` is the superset
/// agents use for broad exploration; `Code` is the focused default;
/// `Docs` answers "where is this documented" without code noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ContentScope {
    #[default]
    All,
    Code,
    Docs,
}

impl ContentScope {
    pub fn from_flag(content: Option<&str>, include_text_files: bool) -> Self {
        match content.map(str::to_ascii_lowercase).as_deref() {
            Some("code") => Self::Code,
            Some("docs") => Self::Docs,
            _ if include_text_files => Self::All,
            _ => Self::Code,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FileType {
    pub language: &'static str,
    pub category: FileCategory,
}

/// Config-shaped basenames: compound config file conventions regardless of
/// extension category — `vite.config.ts` / `tailwind.config.cjs` are config
/// files even though `.ts`/`.cjs` are code extensions. Shared by the docs
/// scope admission and the search-side manifest family.
pub fn is_config_shaped_basename(name: &str) -> bool {
    let b = name.to_ascii_lowercase();
    b.contains(".config.")
        || b.starts_with("tsconfig")
        || b.contains(".conf.")
        || b.ends_with(".conf")
}

/// Scope-aware walk. The docs scope walks the code+docs extension superset
/// and then retains Document-category files plus config-shaped basenames —
/// the pure extension-set walk could never admit `vite.config.ts` (a config
/// file with a code extension), so config locator queries answered from the
/// docs scope could not see it (measured on the oce-benchmark config
/// category). Explicit extension overrides skip the superset walk entirely.
pub fn walk_files_scoped(
    root: &Path,
    content_scope: ContentScope,
    ignore_dirs: Option<&HashSet<String>>,
) -> Vec<PathBuf> {
    let mut exts = filter_extensions_scoped(None, content_scope);
    if content_scope != ContentScope::Docs {
        return walk_files(root, &exts, ignore_dirs);
    }
    exts.extend(filter_extensions_scoped(None, ContentScope::Code));
    walk_files(root, &exts, ignore_dirs)
        .into_iter()
        .filter(|path| {
            let as_str = path.to_str();
            let is_document = as_str
                .map(category_for_path)
                .is_some_and(|c| matches!(c, Some(FileCategory::Document)));
            is_document
                || as_str
                    .and_then(|p| p.rsplit('/').next())
                    .map(is_config_shaped_basename)
                    .unwrap_or(false)
        })
        .collect()
}

pub fn file_types() -> Vec<(&'static str, FileType)> {
    vec![
        (
            ".py",
            FileType {
                language: "python",
                category: FileCategory::Code,
            },
        ),
        (
            ".js",
            FileType {
                language: "javascript",
                category: FileCategory::Code,
            },
        ),
        (
            ".jsx",
            FileType {
                language: "javascript",
                category: FileCategory::Code,
            },
        ),
        // ES-module Node sources (.mjs/.cjs) are plain JavaScript syntax; the
        // tree-sitter grammar applies unchanged.
        (
            ".mjs",
            FileType {
                language: "javascript",
                category: FileCategory::Code,
            },
        ),
        (
            ".cjs",
            FileType {
                language: "javascript",
                category: FileCategory::Code,
            },
        ),
        (
            ".ts",
            FileType {
                language: "typescript",
                category: FileCategory::Code,
            },
        ),
        (
            ".tsx",
            FileType {
                language: "typescript",
                category: FileCategory::Code,
            },
        ),
        (
            ".go",
            FileType {
                language: "go",
                category: FileCategory::Code,
            },
        ),
        (
            ".rs",
            FileType {
                language: "rust",
                category: FileCategory::Code,
            },
        ),
        (
            ".java",
            FileType {
                language: "java",
                category: FileCategory::Code,
            },
        ),
        (
            ".kt",
            FileType {
                language: "kotlin",
                category: FileCategory::Code,
            },
        ),
        (
            ".kts",
            FileType {
                language: "kotlin",
                category: FileCategory::Code,
            },
        ),
        (
            ".rb",
            FileType {
                language: "ruby",
                category: FileCategory::Code,
            },
        ),
        (
            ".php",
            FileType {
                language: "php",
                category: FileCategory::Code,
            },
        ),
        (
            ".c",
            FileType {
                language: "c",
                category: FileCategory::Code,
            },
        ),
        (
            ".h",
            FileType {
                language: "c",
                category: FileCategory::Code,
            },
        ),
        (
            ".cpp",
            FileType {
                language: "cpp",
                category: FileCategory::Code,
            },
        ),
        (
            ".hpp",
            FileType {
                language: "cpp",
                category: FileCategory::Code,
            },
        ),
        (
            ".cs",
            FileType {
                language: "csharp",
                category: FileCategory::Code,
            },
        ),
        (
            ".swift",
            FileType {
                language: "swift",
                category: FileCategory::Code,
            },
        ),
        (
            ".scala",
            FileType {
                language: "scala",
                category: FileCategory::Code,
            },
        ),
        (
            ".sbt",
            FileType {
                language: "scala",
                category: FileCategory::Code,
            },
        ),
        (
            ".ex",
            FileType {
                language: "elixir",
                category: FileCategory::Code,
            },
        ),
        (
            ".exs",
            FileType {
                language: "elixir",
                category: FileCategory::Code,
            },
        ),
        (
            ".dart",
            FileType {
                language: "dart",
                category: FileCategory::Code,
            },
        ),
        (
            ".lua",
            FileType {
                language: "lua",
                category: FileCategory::Code,
            },
        ),
        (
            ".sql",
            FileType {
                language: "sql",
                category: FileCategory::Code,
            },
        ),
        (
            ".xml",
            // MyBatis mapper XML carries the business SQL layer in Java
            // repos (42 mapper files in jcfx alone). Without it the search
            // index is blind to SQL-level filters/aliases - measured as the
            // #1 cause of multi-retry search loops in real agent sessions
            // (mirror_flag / proxy_package_qty both hidden in mapper XML).
            // No tree-sitter grammar registered -> line-fallback chunking,
            // BM25 matches the Chinese comment/SQL text directly.
            FileType {
                language: "xml",
                category: FileCategory::Code,
            },
        ),
        (
            ".sh",
            FileType {
                language: "bash",
                category: FileCategory::Code,
            },
        ),
        (
            ".bash",
            FileType {
                language: "bash",
                category: FileCategory::Code,
            },
        ),
        (
            ".zig",
            FileType {
                language: "zig",
                category: FileCategory::Code,
            },
        ),
        (
            ".hs",
            FileType {
                language: "haskell",
                category: FileCategory::Code,
            },
        ),
        (
            ".md",
            FileType {
                language: "markdown",
                category: FileCategory::Document,
            },
        ),
        (
            ".yaml",
            FileType {
                language: "yaml",
                category: FileCategory::Document,
            },
        ),
        (
            ".yml",
            FileType {
                language: "yaml",
                category: FileCategory::Document,
            },
        ),
        (
            ".toml",
            FileType {
                language: "toml",
                category: FileCategory::Document,
            },
        ),
        (
            ".json",
            FileType {
                language: "json",
                category: FileCategory::Document,
            },
        ),
        (
            ".html",
            FileType {
                language: "html",
                category: FileCategory::Code,
            },
        ),
        (
            ".htm",
            FileType {
                language: "html",
                category: FileCategory::Code,
            },
        ),
        (
            ".vue",
            FileType {
                language: "vue",
                category: FileCategory::Code,
            },
        ),
        (
            ".svelte",
            FileType {
                language: "svelte",
                category: FileCategory::Code,
            },
        ),
        (
            ".css",
            FileType {
                language: "css",
                category: FileCategory::Code,
            },
        ),
        (
            ".scss",
            FileType {
                language: "scss",
                category: FileCategory::Code,
            },
        ),
        (
            ".sass",
            FileType {
                language: "scss",
                category: FileCategory::Code,
            },
        ),
        (
            ".less",
            FileType {
                language: "css",
                category: FileCategory::Code,
            },
        ),
    ]
}

pub fn language_for_path(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?;
    let dot_ext = format!(".{}", ext.to_lowercase());
    file_types()
        .iter()
        .find(|(e, _)| *e == dot_ext)
        .map(|(_, ft)| ft.language)
}

/// Authoritative code/non-code verdict for a path, from the same `file_types`
/// table the walker indexes with. Keeping this in one place prevents the
/// penalty drift: a hand-copied extension list misclassifies whatever the
/// walker legitimately indexes as code.
pub fn category_for_path(file_path: &str) -> Option<FileCategory> {
    let path = Path::new(file_path);
    let ext = path.extension()?.to_str()?;
    let dot_ext = format!(".{}", ext.to_lowercase());
    file_types()
        .iter()
        .find(|(e, _)| *e == dot_ext)
        .map(|(_, ft)| ft.category)
}

/// Default per-file read cap for everything the indexer touches.
/// Generated artifacts (bundle JS, machine-written JSON/YAML state) are what
/// crosses it, and they carry no retrieval value.
pub const MAX_SOURCE_BYTES: u64 = 1_000_000;

/// Raised cap for prose. A long design doc or merged `CHANGELOG.md` is a
/// legitimate answer target and used to disappear from the index without a
/// word; structured config keeps the default cap so `pnpm-lock.yaml`-shaped
/// files stay out.
pub const MAX_PROSE_BYTES: u64 = 8_000_000;

/// How many bytes of one file the indexer may read, decided from the same
/// `file_types` table that admitted it - a hand-copied extension list here
/// would misclassify whatever the walker legitimately indexes.
pub fn max_bytes_for_path(path: &Path) -> u64 {
    if language_for_path(path) == Some("markdown") {
        MAX_PROSE_BYTES
    } else {
        MAX_SOURCE_BYTES
    }
}

/// Byte cap for a repository-relative path, for callers holding only the
/// indexed path string (coverage reporting over file stamps).
pub fn max_bytes_for_rel_path(file_path: &str) -> u64 {
    max_bytes_for_path(Path::new(file_path))
}

pub fn default_ignored_dirs() -> HashSet<String> {
    [
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".cache",
        ".semble",
        ".next",
        "dist",
        "build",
        // Java/Maven build output: with .xml now indexed, target/classes
        // would duplicate every mapper XML (src copy + build copy).
        "target",
        ".eggs",
        // Absorbed from OCE source_filter (IGNORED_DIRECTORY_NAMES): the same
        // dependency/IDE/generated dirs that a self-hosted retrieval service
        // filters before chunking. All are non-source by construction.
        "vendor",
        "generated",
        "coverage",
        "bower_components",
        "site-packages",
        ".gradle",
        ".idea",
        ".vscode",
        ".turbo",
        ".nuxt",
        ".output",
        ".svelte-kit",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

pub fn filter_extensions(
    extensions: Option<&HashSet<String>>,
    include_text_files: bool,
) -> HashSet<String> {
    let scope = if include_text_files {
        ContentScope::All
    } else {
        ContentScope::Code
    };
    filter_extensions_scoped(extensions, scope)
}

pub fn filter_extensions_scoped(
    extensions: Option<&HashSet<String>>,
    scope: ContentScope,
) -> HashSet<String> {
    if let Some(ext) = extensions {
        return ext.clone();
    }
    let mut categories = HashSet::new();
    match scope {
        ContentScope::All => {
            categories.insert(FileCategory::Code);
            categories.insert(FileCategory::Document);
        }
        ContentScope::Code => {
            categories.insert(FileCategory::Code);
        }
        ContentScope::Docs => {
            categories.insert(FileCategory::Document);
        }
    }
    file_types()
        .iter()
        .filter(|(_, ft)| categories.contains(&ft.category))
        .map(|(ext, _)| ext.to_string())
        .collect()
}

pub fn walk_files(
    root: &Path,
    extensions: &HashSet<String>,
    ignore_dirs: Option<&HashSet<String>>,
) -> Vec<PathBuf> {
    let default_ignored = default_ignored_dirs();
    let all_ignored: HashSet<&str> = default_ignored
        .iter()
        .map(|s| s.as_str())
        .chain(
            ignore_dirs
                .into_iter()
                .flat_map(|s| s.iter().map(|s| s.as_str())),
        )
        .collect();

    let mut ob = OverrideBuilder::new(root);
    for dir in &all_ignored {
        let _ = ob.add(&format!("!**/{dir}"));
    }
    let overrides = ob
        .build()
        .unwrap_or_else(|_| OverrideBuilder::new(root).build().unwrap());

    let walker = WalkBuilder::new(root)
        .overrides(overrides)
        .hidden(false)
        .parents(false)
        .git_ignore(true)
        .git_global(false)
        .git_exclude(false)
        .sort_by_file_name(|a, b| a.cmp(b))
        .build();

    let mut files = Vec::new();
    for result in walker {
        let entry = match result {
            Ok(e) => e,
            Err(_) => continue,
        };

        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }

        let path = entry.path();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            let dot_ext = format!(".{}", ext.to_lowercase());
            if extensions.contains(&dot_ext) {
                if is_likely_minified(path) {
                    continue;
                }
                files.push(path.to_path_buf());
            }
        }
    }

    files
}

/// Heuristic to skip minified / bundled assets that pollute search results.
/// Filename-pattern only: `.min.js`, `.min.css`, `.bundle.js`, etc., plus
/// exact lockfile names whose `.json` extension would otherwise pass the
/// extension allowlist (OCE-style admission: only block names that intersect
/// the allowlist; other generated suffixes are already excluded by it).
pub fn is_likely_minified(path: &Path) -> bool {
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        let lower = name.to_lowercase();
        if LOCKFILE_NAMES.contains(&lower.as_str()) {
            return true;
        }
        for pat in MINIFIED_FILENAME_PATTERNS {
            if lower.contains(pat) {
                return true;
            }
        }
    }
    false
}

/// Exact lockfile names inside the extension allowlist. Lock files are
/// machine-generated state snapshots with no retrieval value; one
/// `package-lock.json` can be hundreds of thousands of lines.
const LOCKFILE_NAMES: &[&str] = &[
    "package-lock.json",
    "npm-shrinkwrap.json",
    // `.yaml` is in the extension allowlist, so this one needs the same
    // treatment as the `.json` lock files above; `yarn.lock` / `Cargo.lock` /
    // `uv.lock` never pass the allowlist in the first place.
    "pnpm-lock.yaml",
];

const MINIFIED_FILENAME_PATTERNS: &[&str] = &[
    ".min.js",
    ".min.mjs",
    ".min.css",
    ".bundle.js",
    ".bundle.css",
    "-min.js",
    "-min.css",
    ".prod.js",
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn detects_dot_min_suffix() {
        assert!(is_likely_minified(&PathBuf::from("vendor.min.js")));
        assert!(is_likely_minified(&PathBuf::from("a/b/lib.min.css")));
    }

    #[test]
    fn detects_bundle_pattern() {
        assert!(is_likely_minified(&PathBuf::from("app.bundle.js")));
        assert!(is_likely_minified(&PathBuf::from("dist/styles.bundle.css")));
    }

    #[test]
    fn detects_dash_min() {
        assert!(is_likely_minified(&PathBuf::from("lib-min.js")));
    }

    #[test]
    fn skips_normal_source_files() {
        assert!(!is_likely_minified(&PathBuf::from("normal.js")));
        assert!(!is_likely_minified(&PathBuf::from("src/main.rs")));
        assert!(!is_likely_minified(&PathBuf::from("auth.ts")));
    }

    #[test]
    fn detects_lockfiles_inside_allowlist() {
        assert!(is_likely_minified(&PathBuf::from("package-lock.json")));
        assert!(is_likely_minified(&PathBuf::from("npm-shrinkwrap.json")));
        assert!(is_likely_minified(&PathBuf::from("pnpm-lock.yaml")));
        assert!(is_likely_minified(&PathBuf::from("sub/pnpm-lock.yaml")));
        // 大小写不敏感（macOS/Windows 文件系统语义对齐）
        assert!(is_likely_minified(&PathBuf::from("PACKAGE-LOCK.JSON")));
        // 普通 .json 配置不受影响
        assert!(!is_likely_minified(&PathBuf::from("tsconfig.json")));
        assert!(!is_likely_minified(&PathBuf::from("package.json")));
    }

    #[test]
    fn prose_gets_a_raised_size_cap() {
        // A merged CHANGELOG or long design doc is an answer target; it used to
        // vanish under the flat 1 MiB cap.
        assert_eq!(max_bytes_for_path(&PathBuf::from("CHANGELOG.md")), MAX_PROSE_BYTES);
        assert_eq!(max_bytes_for_rel_path("docs/design.md"), MAX_PROSE_BYTES);
        // Structured config keeps the default cap: machine-written state above
        // it is noise, not prose.
        assert_eq!(max_bytes_for_rel_path("config.yaml"), MAX_SOURCE_BYTES);
        assert_eq!(max_bytes_for_rel_path("data.json"), MAX_SOURCE_BYTES);
        assert_eq!(max_bytes_for_rel_path("src/main.rs"), MAX_SOURCE_BYTES);
        // Unrecognised extensions fall back to the default, never to 0.
        assert_eq!(max_bytes_for_rel_path("notes.unknown"), MAX_SOURCE_BYTES);
        assert!(MAX_PROSE_BYTES > MAX_SOURCE_BYTES);
    }
}
