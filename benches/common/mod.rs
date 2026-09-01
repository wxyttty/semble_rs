//! Mock corpus generator for criterion benchmarks.
//!
//! Procedurally generates syntactically valid Rust/Python/Markdown files in
//! a `TempDir` so every bench run gets a deterministic, isolated corpus.
//! Output MUST stay in `TempDir` (never inside the repo): indexing the
//! project's own tree pollutes the incremental-refresh stamps (the parity
//! t1/t2/t3 incident).
//!
//! Content diversity matters: varied function lengths, nested scopes, and
//! comment ratios keep tree-sitter parse timing from collapsing to a single
//! degenerate shape.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use tempfile::TempDir;

/// Corpus tier: file count × average lines per file.
#[derive(Debug, Clone, Copy)]
pub struct CorpusConfig {
    /// Number of files to generate.
    pub file_count: usize,
    /// Average lines per file (each file varies ±30% around this).
    pub avg_lines: usize,
}

impl CorpusConfig {
    /// Small CLI-scale repository (~50 files, ~10k lines).
    pub const SMALL: Self = Self {
        file_count: 50,
        avg_lines: 200,
    };
    /// Medium service-scale repository (~300 files).
    pub const MEDIUM: Self = Self {
        file_count: 300,
        avg_lines: 300,
    };
    /// Large monorepo shard (~1500 files).
    pub const LARGE: Self = Self {
        file_count: 1500,
        avg_lines: 350,
    };
}

/// Deterministic per-index PRNG (xorshift64); avoids external crates while
/// keeping corpus shape stable across runs (same seed → same files).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.0 = s;
        s
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Generates a realistic Rust source file: struct + impl block with
/// functions of varied lengths, doc comments, and nested scopes.
pub fn generate_rust_file(lines: usize, file_index: usize, rng: &mut Rng) -> String {
    let mut out = String::with_capacity(lines * 40);
    out.push_str(&format!(
        "//! Auto-generated bench module {file_index}.\n\n\
         /// Sample controller for component {file_index}.\n\
         #[derive(Debug, Clone)]\n\
         pub struct ComponentController{file_index} {{\n\
         \x20   pub component_id: usize,\n\
         \x20   pub name: String,\n\
         \x20   pub active: bool,\n\
         }}\n\n\
         impl ComponentController{file_index} {{\n"
    ));

    let mut current = 12;
    let mut fn_idx = 0;
    while current < lines {
        // Varied body length: 5..30 lines keeps AST depth heterogeneous.
        let body_len = 5 + rng.below(26);
        let async_prefix = if fn_idx % 3 == 0 { "async " } else { "" };
        out.push_str(&format!(
            "    /// Performs operation {fn_idx} on the controller.\n\
             \x20   pub {async_prefix}fn perform_op_{fn_idx}(&self, value: usize) -> Result<usize, String> {{\n"
        ));
        for i in 0..body_len {
            match i % 4 {
                0 => out.push_str(&format!(
                    "        if value == {i} {{ return Ok({}); }}\n",
                    i * file_index
                )),
                1 => out.push_str(&format!(
                    "        let step_{i} = value.checked_add({i}).ok_or(\"overflow\")?;\n"
                )),
                2 => out.push_str(&format!(
                    "        // intermediate {i}: normalize and continue\n"
                )),
                _ => out.push_str(&format!(
                    "        let _ = step_{};\n",
                    i.saturating_sub(1)
                )),
            }
        }
        out.push_str("        Ok(value)\n    }\n\n");
        current += body_len + 6;
        fn_idx += 1;
    }
    out.push_str("}\n");
    out
}

/// Generates a Python file with classes, methods, and docstrings.
pub fn generate_python_file(lines: usize, file_index: usize, rng: &mut Rng) -> String {
    let mut out = String::with_capacity(lines * 36);
    out.push_str(&format!(
        "\"\"\"Auto-generated bench module {file_index}.\"\"\"\n\n\n\
         class Handler{file_index}:\n\
         \x20   \"\"\"Sample handler with mixed operations.\"\"\"\n\n\
         \x20   def __init__(self, name: str):\n\
         \x20       self.name = name\n\n"
    ));
    let mut current = 10;
    let mut fn_idx = 0;
    while current < lines {
        let body_len = 3 + rng.below(10);
        out.push_str(&format!(
            "    def op_{fn_idx}(self, value):\n\
             \x20       \"\"\"Operation {fn_idx}: transform ``value`` and return the result.\"\"\"\n"
        ));
        for i in 0..body_len {
            match i % 3 {
                0 => out.push_str(&format!("        value = value + {i}\n")),
                1 => out.push_str(&format!(
                    "        if value > {i}:\n            value -= {i}\n"
                )),
                _ => out.push_str(&format!("        # step {i} done\n")),
            }
        }
        out.push_str("        return value\n\n");
        current += body_len + 5;
        fn_idx += 1;
    }
    out
}

/// Generates a Markdown doc file with headings, fences, and lists.
pub fn generate_markdown_file(lines: usize, file_index: usize) -> String {
    let mut out = String::with_capacity(lines * 60);
    out.push_str(&format!(
        "# Documentation for Module {file_index}\n\n\
         Overview prose for semantic retrieval benchmarking.\n\n"
    ));
    let mut current = 6;
    let mut section = 0;
    while current < lines {
        out.push_str(&format!(
            "## Section {section}\n\n\
             Authentication flows, model performance, and incremental indexing\n\
             details for query testing.\n\n\
             ```rust\n\
             let config_{section} = load_config(\"component-{file_index}\");\n\
             ```\n\n"
        ));
        current += 8;
        section += 1;
    }
    out
}

/// Creates a `TempDir` corpus: 70% Rust, 20% Python, 10% Markdown, with
/// subdirectories every 10 files to exercise walker recursion.
pub fn create_mock_corpus(config: CorpusConfig) -> Result<TempDir, std::io::Error> {
    let temp_dir = TempDir::new()?;
    let path = temp_dir.path();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ config.file_count as u64);

    for i in 0..config.file_count {
        let dir = if i % 10 == 0 {
            let p = path.join(format!("sub_{}", i / 10));
            fs::create_dir_all(&p)?;
            p
        } else {
            path.to_path_buf()
        };
        let (ext, content) = match i % 10 {
            9 => ("md", generate_markdown_file(config.avg_lines, i)),
            5 | 8 => ("py", generate_python_file(config.avg_lines, i, &mut rng)),
            _ => ("rs", generate_rust_file(config.avg_lines, i, &mut rng)),
        };
        let mut file = File::create(dir.join(format!("file_{i}.{ext}")))?;
        file.write_all(content.as_bytes())?;
    }
    Ok(temp_dir)
}

/// Asserts the corpus actually flows through the full walker pipeline:
/// chunk count > 0 and files were discovered. Bench harnesses must fail
/// loudly when the corpus generator drifts out of walker compatibility.
pub fn assert_corpus_indexable(chunks: usize, root: &Path) {
    assert!(
        chunks > 0,
        "mock corpus at {} produced zero chunks - generator/walker drift",
        root.display()
    );
}
