use std::io::Read;
use std::io::Write as IoWrite;
use std::process;
use std::time::Instant;

use clap::{Parser, Subcommand};

use semble::digest::{self, Format};
use semble::encoder::StaticEncoder;
use semble::filter::smart_strip;
use semble::index::SembleIndex;
use semble::outline::extract_signature_near;
use semble::plan::{build_plan, print_plan};
use semble::render_dep_tree;
use semble::stats::format_savings_report;
use semble::telemetry::record_search;
use semble::tree::{render as render_tree, TreeOptions};
use semble::types::{Freshness, SearchResult, SkippedFiles};
use semble::utils::{file_chunk_ranges, format_results, is_git_url, resolve_chunk_detailed};

#[derive(Parser)]
#[command(
    name = "semble_rs",
    version,
    about = "Fast and Accurate Code Search for Agents"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Resolve an exact symbol to its definition / callers / implementations
    Navigate {
        /// Exact symbol name (case-sensitive)
        symbol: String,
        /// Relation to resolve: definition | references | callers | implementations | tests
        #[arg(long = "relation", default_value = "definition")]
        relation: String,
        /// Local path (default: current directory)
        #[arg(default_value = ".")]
        path: String,
        /// Number of results
        #[arg(short = 'k', long = "top-k", default_value = "20")]
        top_k: usize,
        /// Output as JSON
        #[arg(long)]
        json: bool,
        /// Embedding model override (navigate itself is syntax-only)
        #[arg(long)]
        model: Option<String>,
    },
    /// Incrementally refresh this repo's index for changed files only (internal)
    #[command(hide = true)]
    Refresh {
        /// Local path (default: current directory)
        #[arg(default_value = ".")]
        path: String,
    },
    /// Batch-query an indexed repo in one process (tuning harness)
    /// Query file: JSONL with at least {"text": "..."}; optional "qid".
    #[command(hide = true)]
    Bench {
        /// Local path (default: current directory)
        #[arg(default_value = ".")]
        path: String,
        /// Path to JSONL query file
        #[arg(long)]
        queries: String,
        /// Results per query
        #[arg(short = 'k', long = "top-k", default_value = "10")]
        top_k: usize,
        /// Content scope: code | all | docs
        #[arg(long)]
        content: Option<String>,
        /// Embedding model override (HF repo id or local path).
        #[arg(long)]
        model: Option<String>,
    },
    /// Search a codebase with keyword/symbol query
    Search {
        /// Keyword, symbol, or function name to search for
        query: String,
        /// Local path or git URL (default: current directory)
        #[arg(default_value = ".")]
        path: String,
        /// Number of results
        #[arg(short = 'k', long = "top-k", default_value = "10")]
        top_k: usize,
        /// Also index non-code text files (.md, .yaml, .json, etc.)
        #[arg(long)]
        include_text_files: bool,
        /// Index content scope: all, code, or docs (overrides --include-text-files)
        #[arg(long = "content", value_parser = ["all", "code", "docs"])]
        content: Option<String>,
        /// Assemble results to fit a total line budget instead of capping by count
        #[arg(long)]
        line_budget: Option<usize>,
        /// Output as JSON (for agent/tool integration)
        #[arg(long)]
        json: bool,
        /// Progressive output projection: minimal caps each snippet at 10 lines
        /// and total output at ~8k chars; standard at 30 lines / ~20k chars
        #[arg(long = "detail", value_parser = ["minimal", "standard", "full"], default_value = "full")]
        detail: Option<String>,
        /// Compact output: file paths, scores, and match lines only (minimal tokens)
        #[arg(long)]
        compact: bool,
        /// Strip comments from code chunks in JSON output to reduce tokens
        #[arg(long)]
        strip: bool,
        /// Outline output: one signature line per chunk (smallest token footprint)
        #[arg(long)]
        outline: bool,
        /// Surrounding source lines to show above/below each result chunk
        /// (0 disables; read from disk on demand, never stored in the index)
        #[arg(long = "context-lines", default_value_t = 0)]
        context_lines: usize,
        /// Group results by directory + cap match lines at 3 per chunk
        #[arg(long)]
        group: bool,
        /// Fuse repeated queries into one ranked list (reciprocal-rank) instead
        /// of printing one group per query
        #[arg(long)]
        fuse: bool,
        /// Extra query group to run in the same index/scope. Repeatable; groups
        /// print separately unless --fuse merges them.
        #[arg(long = "also")]
        also: Vec<String>,
        /// Restrict this query to paths matching a glob. Repeatable; a leading
        /// `!` excludes; the last matching rule wins (same rules as `rg --glob`).
        #[arg(long = "glob")]
        globs: Vec<String>,
        /// Restrict this query to these languages (comma-separated),
        /// e.g. rust,python. Narrows results, never rebuilds the index.
        #[arg(long, value_delimiter = ',')]
        lang: Option<Vec<String>>,
        /// Embedding model (HF repo id or local path).
        /// Overrides SEMBLE_MODEL_PATH; default: minishlab/potion-code-16M-v2.
        #[arg(long)]
        model: Option<String>,
        /// Rerank results with the local LateOn-Code-edge model (~100ms,
        /// skipped for CJK queries unless "on"): off|auto|on. Default off so
        /// CLI output stays byte-stable for benchmarks.
        #[arg(long, default_value = "off")]
        rerank: String,
    },
    /// Find code similar to a specific location
    FindRelated {
        /// File path as shown in search results
        file_path: String,
        /// Line number (1-indexed)
        line: usize,
        /// Local path or git URL (default: current directory)
        #[arg(default_value = ".")]
        path: String,
        /// Number of results
        #[arg(short = 'k', long = "top-k", default_value = "10")]
        top_k: usize,
        /// Also index non-code text files
        #[arg(long)]
        include_text_files: bool,
        /// Index content scope: all, code, or docs
        #[arg(long = "content", value_parser = ["all", "code", "docs"])]
        content: Option<String>,
        /// Output as JSON (for agent/tool integration)
        #[arg(long)]
        json: bool,
        /// Embedding model (HF repo id or local path).
        #[arg(long)]
        model: Option<String>,
    },
    /// Show what a file depends on and what symbols it defines
    Deps {
        /// File path (relative to project root)
        file_path: String,
        /// Local path (default: current directory)
        #[arg(default_value = ".")]
        path: String,
        /// Output as JSON
        #[arg(long)]
        json: bool,
        /// Output as Graphviz DOT (pipe into `dot -Tpng > graph.png`)
        #[arg(long)]
        dot: bool,
        /// Output as ASCII dependency tree (transitive imports)
        #[arg(long)]
        tree: bool,
        /// Max tree depth (with --tree)
        #[arg(long)]
        max_depth: Option<usize>,
    },
    /// Show all files affected if a file changes (transitive)
    Impact {
        /// File path (relative to project root)
        file_path: String,
        /// Local path (default: current directory)
        #[arg(default_value = ".")]
        path: String,
        /// Output as JSON
        #[arg(long)]
        json: bool,
        /// Output as Graphviz DOT
        #[arg(long)]
        dot: bool,
        /// Output as ASCII reverse-dependency tree (who depends on this)
        #[arg(long)]
        tree: bool,
        /// Max tree depth (with --tree)
        #[arg(long)]
        max_depth: Option<usize>,
        /// Append git-history co-change partners: files with no static
        /// import edge to this file but that repeatedly changed in the same
        /// commits (recency-decayed, pi-fovea-style heat memory)
        #[arg(long)]
        cochange: bool,
    },
    /// AST pattern match — wraps `ast-grep` for "find every `fn $name($$$)`"
    /// style structural queries that semantic search can't express.
    FindPattern {
        /// ast-grep pattern, e.g. `"fn $name($$$)"`
        pattern: String,
        /// Local path (default: current directory)
        #[arg(default_value = ".")]
        path: String,
        /// Language hint passed to ast-grep (rust, python, javascript, ...)
        #[arg(long)]
        lang: Option<String>,
        /// Compact one-line-per-match output
        #[arg(long)]
        compact: bool,
    },
    /// Recommend a token-efficient exploration flow for a task
    Plan {
        /// Natural-language task or feature to investigate
        task: String,
        /// Local path or git URL (default: current directory)
        #[arg(default_value = ".")]
        path: String,
        /// Number of candidate chunks to use
        #[arg(short = 'k', long = "top-k", default_value = "8")]
        top_k: usize,
        /// Also index non-code text files (.md, .yaml, .json, etc.)
        #[arg(long)]
        include_text_files: bool,
        /// Index content scope: all, code, or docs (overrides --include-text-files)
        #[arg(long = "content", value_parser = ["all", "code", "docs"])]
        content: Option<String>,
        /// Output as JSON
        #[arg(long)]
        json: bool,
        /// Embedding model (HF repo id or local path).
        #[arg(long)]
        model: Option<String>,
    },
    /// Show token savings and usage stats
    Savings {
        /// Show usage breakdown by call type
        #[arg(long)]
        verbose: bool,
    },
    /// Show index cache health for a repository (files/chunks/staleness)
    Status {
        /// Local path of the indexed repository
        #[arg(default_value = ".")]
        path: String,
        /// Output as JSON
        #[arg(long)]
        json: bool,
        /// Exit non-zero unless an index exists for this path and shows no
        /// drift. Output is unchanged, so scripts can gate on the status code
        /// and still read the report.
        #[arg(long)]
        check_ready: bool,
    },
    /// Print the codebase file tree (gitignore-aware, no `ls -R` token explosion)
    Tree {
        /// Local path or git URL (default: current directory)
        #[arg(default_value = ".")]
        path: String,
        /// Show directories only
        #[arg(short = 'd', long)]
        dirs_only: bool,
        /// Limit tree depth
        #[arg(long)]
        max_depth: Option<usize>,
        /// Append top-level symbols (fn, struct, class, enum, ...) per file
        #[arg(long)]
        symbols: bool,
        /// Filter languages (comma-separated, e.g. rust,python)
        #[arg(long, value_delimiter = ',')]
        lang: Option<Vec<String>>,
        /// Also index non-code text files
        #[arg(long)]
        include_text_files: bool,
        /// Index content scope: all, code, or docs
        #[arg(long = "content", value_parser = ["all", "code", "docs"])]
        content: Option<String>,
    },
    /// Encode text to a Model2Vec embedding vector (JSON output)
    Encode {
        /// Text to encode. If omitted, reads sentences from --file or stdin (one per line).
        text: Option<String>,
        /// Read sentences from a file (one per line).
        #[arg(long)]
        file: Option<String>,
        /// Override SEMBLE_MODEL_PATH / default model (HF repo id or local path).
        #[arg(long)]
        model: Option<String>,
    },
    /// Compress build/test/install/CI output (cargo, pnpm, tsc, pytest, GitHub Actions)
    Digest {
        /// Input file. If omitted, reads from stdin.
        file: Option<String>,
        /// Force a specific format (auto-detects if omitted).
        /// Values: cargo, pnpm, tsc, pytest, ci.
        #[arg(long, default_value = "auto")]
        format: String,
        /// Print the detected format on stderr.
        #[arg(long)]
        show_format: bool,
    },
    /// Run an MCP JSON-RPC server over stdin/stdout with an in-process index cache
    Mcp {
        /// Also index non-code text files (.md, .yaml, .json, etc.)
        #[arg(long)]
        include_text_files: bool,
        /// Reranker policy for search results: auto (default; rerank
        /// non-CJK queries with the local LateOn-Code-edge model, ~100ms),
        /// on (also CJK), off. SEMBLE_RERANK overrides the default.
        #[arg(long, default_value = "auto")]
        rerank: String,
        /// Index content scope: all, code, or docs (overrides --include-text-files)
        #[arg(long = "content", value_parser = ["all", "code", "docs"])]
        content: Option<String>,
        /// Embedding model (HF repo id or local path).
        #[arg(long)]
        model: Option<String>,
        /// Default repository root for tools that omit `repo`; defaults to the
        /// process working directory. Used as the implicit-root fallback.
        #[arg(long)]
        path: Option<String>,
    },
}

/// Bench-only orphan guard: the eval harnesses spawn `semble_rs bench` as a
/// multi-GB child; if the wrapper is SIGKILLed, catch-base-exception handlers
/// cannot run and the child would keep holding its index. Polling getppid
/// covers even kill -9 (parent death re-parents to launchd). Daemon thread:
/// never blocks normal exit.
fn spawn_parent_guard() {
    let initial = std::os::unix::process::parent_id();
    std::thread::spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_secs(2));
        if std::os::unix::process::parent_id() != initial {
            std::process::exit(1);
        }
    });
}

fn main() {
    env_logger::init();
    let cli = Cli::parse();

    if matches!(cli.command, Commands::Bench { .. }) {
        spawn_parent_guard();
    }

    match cli.command {
        Commands::Tree {
            path,
            dirs_only,
            max_depth,
            symbols,
            lang,
            include_text_files,
            content,
        } => {
            let index =
                build_index_scoped(&path, resolve_scope(&content, include_text_files), None);
            let opts = TreeOptions {
                dirs_only,
                max_depth,
                symbols,
                langs: lang.as_deref(),
            };
            let out = render_tree(index.chunks(), index.graph(), &opts);
            print!("{out}");
        }
        Commands::Encode { text, file, model } => {
            let encoder = StaticEncoder::load(model.as_deref()).unwrap_or_else(|e| {
                eprintln!("Failed to load model: {e}");
                process::exit(1);
            });
            let inputs: Vec<String> = if let Some(t) = text {
                vec![t]
            } else {
                let buf = if let Some(f) = file {
                    std::fs::read_to_string(&f).unwrap_or_else(|e| {
                        eprintln!("Error reading {f}: {e}");
                        process::exit(1);
                    })
                } else {
                    let mut s = String::new();
                    if let Err(e) = std::io::stdin().read_to_string(&mut s) {
                        eprintln!("Error reading stdin: {e}");
                        process::exit(1);
                    }
                    s
                };
                let lines: Vec<String> = buf
                    .lines()
                    .filter(|l| !l.trim().is_empty())
                    .map(|s| s.to_string())
                    .collect();
                if lines.is_empty() {
                    eprintln!("No input text.");
                    process::exit(1);
                }
                lines
            };
            let arr = encoder.encode_batch(&inputs).unwrap_or_else(|e| {
                eprintln!("Encoding failed: {e}");
                process::exit(1);
            });
            let rows: Vec<Vec<f32>> = arr.outer_iter().map(|r| r.to_vec()).collect();
            let json = if rows.len() == 1 {
                serde_json::to_string(&rows[0])
            } else {
                serde_json::to_string(&rows)
            }
            .unwrap_or_else(|e| {
                eprintln!("Serialization failed: {e}");
                process::exit(1);
            });
            println!("{json}");
        }
        Commands::Digest {
            file,
            format,
            show_format,
        } => {
            let text = match file {
                Some(path) => std::fs::read_to_string(&path).unwrap_or_else(|e| {
                    eprintln!("Error reading {path}: {e}");
                    process::exit(1);
                }),
                None => {
                    let mut buf = String::new();
                    if let Err(e) = std::io::stdin().read_to_string(&mut buf) {
                        eprintln!("Error reading stdin: {e}");
                        process::exit(1);
                    }
                    buf
                }
            };
            let fmt = if format == "auto" {
                digest::detect(&text)
            } else {
                Format::parse(&format).unwrap_or_else(|| {
                    eprintln!("Unknown --format value: {format}. Valid: cargo, pnpm, tsc, pytest, ci, auto.");
                    process::exit(1);
                })
            };
            if show_format {
                eprintln!("[digest] format={}", fmt.as_str());
            }
            let out = digest::digest(&text, fmt);
            println!("{out}");
        }
        Commands::Mcp {
            include_text_files,
            content,
            model,
            path,
            rerank,
        } => {
            let rerank_mode = std::env::var("SEMBLE_RERANK")
                .ok()
                .filter(|v| matches!(v.as_str(), "off" | "auto" | "on"))
                .unwrap_or(rerank);
            if let Err(error) = semble::mcp::serve_stdio(
                model,
                rerank_mode,
                resolve_scope(&content, include_text_files),
                path.map(std::path::PathBuf::from),
            ) {
                eprintln!("MCP server error: {error:#}");
                process::exit(1);
            }
        }
        Commands::FindPattern {
            pattern,
            path,
            lang,
            compact,
        } => {
            // Thin wrapper around `ast-grep` for structural pattern matching.
            // Falls back to a clear hint if ast-grep isn't installed.
            let mut cmd = std::process::Command::new("ast-grep");
            cmd.arg("--pattern").arg(&pattern).arg(&path);
            if let Some(l) = lang.as_deref() {
                cmd.arg("--lang").arg(l);
            }
            if compact {
                cmd.arg("--json=stream");
            }
            match cmd.spawn() {
                Ok(mut child) => {
                    let _ = child.wait();
                }
                Err(_) => {
                    eprintln!(
                        "ast-grep is not installed. semble_rs find-pattern is a thin wrapper around it.\n\
                         Install with `brew install ast-grep` or `cargo install ast-grep` and re-run."
                    );
                    process::exit(1);
                }
            }
        }
        Commands::Savings { verbose } => {
            print!("{}", format_savings_report(verbose));
        }
        Commands::Status {
            path,
            json,
            check_ready,
        } => {
            match semble::index::index_status(&path, json) {
                Ok(ready) => {
                    if check_ready && !ready {
                        process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!("status error: {e}");
                    process::exit(1);
                }
            }
        }
        Commands::Deps {
            file_path,
            path,
            json,
            dot,
            tree,
            max_depth,
        } => {
            let index = build_index(&path, false, None);
            let graph = index.graph();

            if dot {
                println!("{}", graph.deps_dot(&file_path));
                return;
            }
            if tree {
                if graph.deps(&file_path).is_none() {
                    eprintln!("File not found in graph: {file_path}");
                    process::exit(1);
                }
                print!("{}", render_dep_tree(graph, &file_path, max_depth, false));
                return;
            }
            if json {
                match graph.deps(&file_path) {
                    Some(node) => {
                        println!(
                            "{}",
                            serde_json::to_string(node).unwrap_or_else(|_| "{}".to_string())
                        );
                    }
                    None => {
                        println!("{{}}");
                    }
                }
            } else {
                match graph.deps(&file_path) {
                    Some(node) => {
                        println!("File: {file_path}");
                        println!();
                        if !node.symbols.is_empty() {
                            println!("Symbols ({}):", node.symbols.len());
                            for sym in &node.symbols {
                                println!("  {} {} (line {})", sym.kind, sym.name, sym.line);
                            }
                            println!();
                        }
                        if !node.depends_on.is_empty() {
                            println!("Depends on ({}):", node.depends_on.len());
                            for dep in &node.depends_on {
                                println!("  {dep}");
                            }
                            println!();
                        }
                        let dependents = graph.dependents(&file_path);
                        if !dependents.is_empty() {
                            println!("Used by ({}):", dependents.len());
                            for dep in &dependents {
                                println!("  {dep}");
                            }
                        }
                        if node.symbols.is_empty()
                            && node.depends_on.is_empty()
                            && dependents.is_empty()
                        {
                            println!("No dependencies or symbols found.");
                        }
                    }
                    None => {
                        eprintln!("File not found in graph: {file_path}");
                        process::exit(1);
                    }
                }
            }
        }
        Commands::Impact {
            file_path,
            path,
            json,
            dot,
            tree,
            max_depth,
            cochange,
        } => {
            let index = build_index(&path, false, None);
            let graph = index.graph();

            if dot {
                println!("{}", graph.impact_dot(&file_path));
                return;
            }
            if tree {
                if graph.deps(&file_path).is_none() && graph.dependents(&file_path).is_empty() {
                    eprintln!("File not found in graph: {file_path}");
                    process::exit(1);
                }
                print!("{}", render_dep_tree(graph, &file_path, max_depth, true));
                return;
            }
            let affected = graph.impact(&file_path);

            // Opt-in co-change partners: files with no static edge that
            // repeatedly changed in the same commits. Static impact stays
            // untouched; partners append below it, recency-decayed.
            let partners = if cochange {
                let root = std::path::PathBuf::from(
                    std::path::Path::new(&path).canonicalize().unwrap_or_else(|_| std::path::PathBuf::from(&path)),
                );
                let history = semble::cochange::cochange_history(&root);
                semble::cochange::cochange_partners(&history, &file_path, &affected)
            } else {
                Vec::new()
            };

            if json {
                // Default JSON stays a plain array (byte-compatible with the
                // pre-cochange contract); the object shape appears only when
                // --cochange opted in.
                if cochange {
                    let payload = serde_json::json!({
                        "affected": affected,
                        "cochange": partners.iter().map(|(p, w)| serde_json::json!({
                            "partner": p, "weight": (w * 1000.0).round() / 1000.0,
                        })).collect::<Vec<_>>(),
                    });
                    println!("{}", serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string()));
                } else {
                    println!(
                        "{}",
                        serde_json::to_string(&affected).unwrap_or_else(|_| "[]".to_string())
                    );
                }
            } else if affected.is_empty() && partners.is_empty() {
                println!("No files affected by changes to {file_path}.");
            } else {
                println!("Impact of {file_path} ({} files affected):", affected.len());
                println!();
                for f in &affected {
                    println!("  {f}");
                }
                if !partners.is_empty() {
                    println!();
                    println!("Co-change partners (no static edge, joint git history, recency-decayed):");
                    println!();
                    for (partner, weight) in &partners {
                        println!("  {partner}  [cochange={:.2}]", weight);
                    }
                }
            }
        }
        Commands::Plan {
            task,
            path,
            top_k,
            include_text_files,
            content,
            json,
            model,
        } => {
            let index = build_index_scoped(
                &path,
                resolve_scope(&content, include_text_files),
                model.as_deref(),
            );
            let results = index.search(task.as_str(), top_k, None, None).results;
            let report = build_plan(&task, &path, top_k, &results);

            if json {
                println!(
                    "{}",
                    serde_json::to_string(&report).unwrap_or_else(|_| "{}".to_string())
                );
            } else {
                print_plan(&report);
            }
        }
        Commands::Navigate {
            symbol,
            relation,
            path,
            top_k,
            json,
            model: _,
        } => {
            let index = build_index_scoped(&path, resolve_scope(&None, false), None);
            let results = index.navigate(&symbol, &relation, top_k, None);
            if json {
                println!(
                    "{}",
                    serde_json::to_string(&results).unwrap_or_else(|_| "[]".to_string())
                );
            } else {
                for r in &results {
                    let c = &r.chunk;
                    let rel = match relation.as_str() {
                        "callers" => "calls",
                        "implementations" => "implements",
                        "tests" => "tests",
                        "references" => "references",
                        _ => "defines",
                    };
                    println!(
                        "{}:{}-{} [{}] {}",
                        c.file_path, c.start_line, c.end_line, rel, symbol
                    );
                }
                if results.is_empty() {
                    println!("No matches for {symbol:?} ({relation}).");
                }
            }
        }
        Commands::Refresh { path } => {
            if let Err(message) = semble::utils::validate_root(std::path::Path::new(&path)) {
                eprintln!("error: {message}");
                process::exit(2);
            }
            let mut index = build_index_scoped(&path, resolve_scope(&None, false), None);
            match index.refresh_incremental() {
                Ok(0) => println!("index already up to date"),
                Ok(changed) => println!("{changed} files refreshed"),
                Err(e) => {
                    eprintln!("refresh failed: {e:#}");
                    process::exit(1);
                }
            }
        }
        Commands::Bench {
            path,
            queries,
            top_k,
            content,
            model,
        } => {
            let index = build_index_scoped(&path, resolve_scope(&content, false), model.as_deref());
            let input = std::fs::read_to_string(&queries).unwrap_or_else(|e| {
                eprintln!("read queries: {e}");
                process::exit(1);
            });
            let stdout = std::io::stdout();
            let mut writer = std::io::BufWriter::new(stdout.lock());
            for line in input.lines() {
                if line.trim().is_empty() {
                    continue;
                }
                let v: serde_json::Value = match serde_json::from_str(line) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("bad query line: {e}");
                        process::exit(1);
                    }
                };
                let text = v["text"].as_str().unwrap_or_default();
                if text.is_empty() {
                    continue;
                }
                let results = index.search(text, top_k, None, None).results;
                let docs: Vec<&str> = results.iter().map(|r| r.chunk.file_path.as_str()).collect();
                let qid = v.get("qid").and_then(|x| x.as_str()).unwrap_or("");
                let scored: Vec<_> = results
                    .iter()
                    .map(|r| serde_json::json!({"path": r.chunk.file_path, "score": r.score}))
                    .collect();
                let _ = writeln!(
                    writer,
                    "{}",
                    serde_json::json!({"qid": qid, "docs": docs, "results": scored})
                );
            }
            let _ = writer.flush();
            if std::env::var_os("SEMBLE_RS_TIMING").is_some()
                || std::env::var_os("SEMBLE_MEM_REPORT").is_some()
            {
                eprintln!(
                    "[semble_rs mem] bench_done peak={:.0}MB",
                    semble::peak_rss_mb()
                );
            }
        }
        Commands::Search {
            query,
            also,
            fuse,
            path,
            top_k,
            include_text_files,
            content,
            line_budget,
            detail,
            json,
            compact,
            strip,
            outline,
            context_lines,
            group,
            globs,
            lang,
            model,
            rerank,
        } => {
            let rerank_mode = std::env::var("SEMBLE_RERANK")
                .ok()
                .filter(|v| matches!(v.as_str(), "off" | "auto" | "on"))
                .unwrap_or(rerank);
            let scope = semble::scope::QueryScope::new(
                &globs,
                lang.as_deref().unwrap_or_default(),
            )
            .unwrap_or_else(|e| {
                eprintln!("error: {e}");
                process::exit(2);
            });
            let index = build_index_scoped(
                &path,
                resolve_scope(&content, include_text_files),
                model.as_deref(),
            );

            let scope_ref = (!scope.is_empty()).then_some(&scope);
            // One search per query. Scores are only comparable inside a single
            // candidate set, so repeated queries stay separate groups unless
            // --fuse asks for rank-based fusion across them.
            let mut groups: Vec<(String, semble::types::SearchOutput)> = Vec::new();
            let mut all_queries = vec![query.clone()];
            for extra in &also {
                if !extra.trim().is_empty() && !all_queries.contains(extra) {
                    all_queries.push(extra.clone());
                }
            }
            for query in &all_queries {
                let started = Instant::now();
                // With reranking on, retrieve a wider pool first: the
                // cross-encoder reorders a larger candidate set than top_k.
                let pool_k = if rerank_mode == "off" {
                    top_k
                } else {
                    top_k.max(semble::rerank::RERANK_POOL)
                };
                let mut output = index.search(query.as_str(), pool_k, None, scope_ref);
                if let Some(info) = semble::rerank::apply_rerank(
                    query,
                    &mut output.results,
                    top_k,
                    &rerank_mode,
                ) {
                    eprintln!(
                        "rerank: {} (pool {}, {} ms)",
                        info.model, info.pool, info.elapsed_ms
                    );
                }
                output.results = semble::search::fit_results_to_line_budget(
                    std::mem::take(&mut output.results),
                    line_budget.unwrap_or(0),
                );
                let _ = record_search(
                    "cli-bench",
                    &path,
                    query,
                    top_k,
                    started.elapsed().as_millis(),
                    &output.results,
                );
                groups.push((query.clone(), output));
            }
            if fuse && groups.len() > 1 {
                let lists: Vec<Vec<SearchResult>> =
                    groups.iter().map(|(_, o)| o.results.clone()).collect();
                let fused = semble::search::fuse_groups(&lists, top_k);
                // Fusion re-picks spans across groups, so the grep leads are
                // recomputed against the merged list.
                let related = semble::search::related_symbol_hints(&fused, index.chunks());
                let weak_match = groups.iter().all(|(_, o)| o.weak_match) && !fused.is_empty();
                let broad = groups.iter().any(|(_, o)| o.broad);
                // Coverage over the fused head, keyed by the joined query —
                // recomputed against the merged list (MCP parity: reusing the
                // first group's value would report facet 0's coverage for a
                // window fusion re-picked across all groups).
                let joined_query = all_queries.join(" ");
                let coverage = semble::search::query_coverage(
                    &joined_query,
                    &fused,
                    index.bm25(),
                    3,
                );
                groups = vec![(
                    "fused".to_string(),
                    semble::types::SearchOutput {
                        results: fused,
                        related_symbols: related,
                        weak_match,
                        broad,
                        coverage,
                    },
                )];
            }
            let trust = index_trust_line(index.freshness(), index.skipped_files());
            // A scope that let no file through makes an empty result set
            // ambiguous otherwise - "not here" rather than "nowhere".
            let trust = match scope_ref {
                Some(scope) => {
                    let (files, chunks) = index.scope_summary(scope);
                    format!(
                        "{trust}; scope {}: {files} files / {chunks} chunks",
                        scope.describe()
                    )
                }
                None => trust,
            };
            let multi = groups.len() > 1;
            let machine = outline || group || compact || json;
            if machine {
                // Machine modes keep stdout byte-stable (pipes, diff-based
                // evals, `--json` array contract); the trust line goes aside.
                eprintln!("{trust}");
            } else {
                // Stated once for the whole run, not per group.
                println!("{trust}\n");
            }
            for (group_no, (query, group_output)) in groups.iter().enumerate() {
                let results =
                    project_results(&group_output.results, detail.as_deref().unwrap_or("full"));
                // Set-level interpretation notes (BCE self-reporting): a weak
                // head means the sought functionality may not live here, and
                // broad mode trades depth for coverage. Human modes print to
                // stdout; machine modes keep stdout byte-stable (pipes,
                // diff-based evals) and route the notes to stderr.
                for (flag, note) in [
                    (
                        group_output.weak_match,
                        "Note: no strongly matching code was found for this query. The fragments below are weak matches - the functionality you are looking for may not be implemented in this codebase (it could live in another repository or service).",
                    ),
                    (
                        group_output.broad,
                        "Note: exploratory query - long excerpts are skeletonized; read the cited file paths and line ranges for full detail.",
                    ),
                ] {
                    if !flag {
                        continue;
                    }
                    if machine {
                        eprintln!("{note}");
                    } else {
                        println!("{note}\n");
                    }
                }
                // Query coverage (ownmem-style): how much of the question the
                // returned window explains. Machine modes route to stderr
                // (stdout stays byte-stable); human modes inline it.
                if let Some(cov) = group_output.coverage {
                    let note = format!(
                        "Coverage: {:.0}% of the query terms are explained by the top results.",
                        cov * 100.0
                    );
                    if machine {
                        eprintln!("{note}");
                    } else {
                        println!("{note}\n");
                    }
                }
                // Optional surrounding-source context: read on demand from disk,
                // never indexed. Keyed by chunk location for the render helpers.
                let context_map = if context_lines > 0 {
                    let mut m = std::collections::HashMap::new();
                    for r in &results {
                        if let Some(text) = index.read_snippet_context(
                            &r.chunk.file_path,
                            r.chunk.start_line,
                            r.chunk.end_line,
                            context_lines,
                        ) {
                            m.insert(r.chunk.location(), text);
                        }
                    }
                    Some(m)
                } else {
                    None
                };
                if multi {
                    let label = format!(
                        "--- group {}: {query:?} ({} results) ---",
                        group_no + 1,
                        results.len()
                    );
                    // Same stdout/stderr split as the trust line: a JSONL or
                    // pipe consumer must never see a non-data line.
                    if machine {
                        eprintln!("{label}");
                    } else {
                        println!("{label}");
                    }
                }
                if json && multi {
                    // JSONL, one object per group: a bare array per group would
                    // not be stream-parseable. One group keeps the array.
                    let body = if strip {
                        stripped_results(&results)
                    } else {
                        results.clone()
                    };
                    let out = serde_json::json!({ "query": query, "results": body });
                    println!("{}", serde_json::to_string(&out).unwrap_or_else(|_| "{}".into()));
                } else if outline {
                    print_outline(&results);
                    print_context_appendix(&results, context_map.as_ref());
                } else if group {
                    print_grouped(&results);
                    print_context_appendix(&results, context_map.as_ref());
                } else if compact {
                    print_compact(&results);
                    print_context_appendix(&results, context_map.as_ref());
                } else if json && strip {
                    print_json_stripped(&results);
                } else if json {
                    print_json(&results);
                } else if results.is_empty() {
                    println!("No results found.");
                } else {
                    println!(
                        "{}",
                        format_results(&format!("Search results for: {query:?}"), &results)
                    );
                    print_context_appendix(&results, context_map.as_ref());
                }
                // Grep leads (BCE related_symbols): symbols the shown context
                // references and this codebase defines, but does not display.
                if !group_output.related_symbols.is_empty() {
                    let mut section = String::from(
                        "Related symbols (referenced above, defined in this codebase - search for them to explore further):\n",
                    );
                    for hint in &group_output.related_symbols {
                        section.push_str(&format!("  - {} ({}:{})\n", hint.name, hint.path, hint.line));
                    }
                    if machine {
                        eprint!("{section}");
                    } else {
                        print!("{section}");
                    }
                }
            }
        }
        Commands::FindRelated {
            file_path,
            line,
            path,
            top_k,
            include_text_files,
            content,
            json,
            model,
        } => {
            let index = build_index_scoped(
                &path,
                resolve_scope(&content, include_text_files),
                model.as_deref(),
            );

            let (chunk, exact) = match resolve_chunk_detailed(index.chunks(), &file_path, line) {
                Some(resolution) => (resolution.chunk.clone(), resolution.exact),
                None => {
                    let ranges = file_chunk_ranges(index.chunks(), &file_path);
                    if ranges.is_empty() {
                        eprintln!(
                            "No indexed chunks found for {file_path}. It may not be part of the index; try `search` instead."
                        );
                    } else {
                        let list = ranges
                            .iter()
                            .map(|(s, e)| format!("{s}-{e}"))
                            .collect::<Vec<_>>()
                            .join(", ");
                        eprintln!(
                            "No chunk at {file_path}:{line}. Indexed line ranges in this file: {list}. Try a line inside a range, or use search."
                        );
                    }
                    process::exit(1);
                }
            };

            let results = index.find_related(&chunk, top_k);
            if json {
                print_json(&results);
            } else if results.is_empty() {
                println!("No related chunks found for {file_path}:{line}.");
            } else {
                let mut header = format!("Chunks related to {file_path}:{line}");
                if !exact {
                    header.push_str(&format!(
                        "\n(No exact chunk at line {line}; using nearest chunk: {})",
                        chunk.location()
                    ));
                }
                println!(
                    "{}",
                    format_results(&header, &results)
                );
            }
        }
    }
}

/// Progressive output projection (ported from code-deep's explore projection):
/// cap per-snippet lines and total characters so agents never receive
/// unbounded output. `full` bypasses projection entirely.
fn project_results(results: &[SearchResult], detail: &str) -> Vec<SearchResult> {
    let (max_snippet_lines, max_chars) = match detail {
        "minimal" => (10usize, 8_000usize),
        "standard" => (30, 20_000),
        _ => return results.to_vec(),
    };
    let mut kept: Vec<SearchResult> = Vec::new();
    let mut total: usize = 0;
    for r in results {
        let mut chunk = r.chunk.clone();
        let snippet_len: usize = {
            let lines: Vec<&str> = chunk.content.lines().collect();
            if lines.len() > max_snippet_lines {
                let keep = max_snippet_lines;
                chunk.content = lines[..keep].join("\n");
                chunk.end_line = chunk.start_line.saturating_add(keep.saturating_sub(1));
            }
            chunk.content.len()
        };
        total += snippet_len;
        if total > max_chars && !kept.is_empty() {
            break;
        }
        let snippet_end = chunk.end_line;
        kept.push(SearchResult {
            channels: r.channels.clone(),
            chunk,
            score: r.score,
            expansion: r.expansion,
            match_lines: r
                .match_lines
                .iter()
                .filter(|m| m.line <= snippet_end)
                .cloned()
                .collect(),
        });
    }
    kept
}

/// One-line index-trust footer for search output. Freshness is always stated;
/// the refused-file count only appears when the index had a coverage gap. A
/// ranked sample plus an undeclared gap reads as "this code does not exist",
/// which is the failure mode worth spending one line to prevent.
fn index_trust_line(freshness: Freshness, skipped: SkippedFiles) -> String {
    let mut line = format!("index: {}", freshness.as_str());
    if !skipped.is_empty() {
        line.push_str(&format!(
            "; {} file(s) over size cap not indexed (largest {} KB)",
            skipped.count,
            skipped.max_bytes / 1024
        ));
    }
    line
}

fn print_compact(results: &[SearchResult]) {
    for r in results {
        println!(
            "{:.4}\t{}:{}-{}",
            r.score, r.chunk.file_path, r.chunk.start_line, r.chunk.end_line
        );
        for ml in &r.match_lines {
            println!("  L{}:\t{}", ml.line, truncate_line(&ml.content, 120));
        }
    }
}

fn print_outline(results: &[SearchResult]) {
    for r in results {
        let match_nums: Vec<usize> = r.match_lines.iter().map(|m| m.line).collect();
        let sig = extract_signature_near(&r.chunk.content, r.chunk.start_line, &match_nums)
            .unwrap_or_else(|| format!("(lines {}-{})", r.chunk.start_line, r.chunk.end_line));
        let match_suffix = if r.match_lines.is_empty() {
            String::new()
        } else {
            format!(" [{}m]", r.match_lines.len())
        };
        println!(
            "{:.4} {}:{}-{}{}\n  {}",
            r.score, r.chunk.file_path, r.chunk.start_line, r.chunk.end_line, match_suffix, sig
        );
    }
}

fn print_grouped(results: &[SearchResult]) {
    use std::collections::BTreeMap;
    let mut by_dir: BTreeMap<String, (f64, Vec<&SearchResult>)> = BTreeMap::new();
    for r in results {
        let dir = std::path::Path::new(&r.chunk.file_path)
            .parent()
            .and_then(|p| p.to_str())
            .unwrap_or("")
            .to_string();
        let entry = by_dir.entry(dir).or_insert((f64::NEG_INFINITY, Vec::new()));
        if r.score > entry.0 {
            entry.0 = r.score;
        }
        entry.1.push(r);
    }
    let mut dirs: Vec<(&String, &(f64, Vec<&SearchResult>))> = by_dir.iter().collect();
    dirs.sort_by(|a, b| {
        b.1 .0
            .partial_cmp(&a.1 .0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    const MAX_MATCH_LINES: usize = 3;
    for (dir, (_, group)) in dirs {
        let has_dir = !dir.is_empty();
        if has_dir {
            println!("{dir}/");
        }
        for r in group {
            let fname = std::path::Path::new(&r.chunk.file_path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(r.chunk.file_path.as_str());
            let indent = if has_dir { "  " } else { "" };
            println!(
                "{indent}{:.4} {fname}:{}-{}",
                r.score, r.chunk.start_line, r.chunk.end_line
            );
            let total = r.match_lines.len();
            for ml in r.match_lines.iter().take(MAX_MATCH_LINES) {
                println!(
                    "{indent}  L{}: {}",
                    ml.line,
                    truncate_line(&ml.content, 100)
                );
            }
            if total > MAX_MATCH_LINES {
                println!("{indent}  ... (+{})", total - MAX_MATCH_LINES);
            }
        }
    }
}

/// Append per-result surrounding-source context (from `--context-lines`).
/// Renders each chunk's expanded context in the `...`-marked form after the
/// compact/outline/grouped body, keyed so agents can read multi-line control
/// flow without a follow-up `read`.
fn print_context_appendix(
    results: &[SearchResult],
    context_map: Option<&std::collections::HashMap<String, String>>,
) {
    let Some(context_map) = context_map else { return };
    if context_map.is_empty() {
        return;
    }
    println!();
    for r in results {
        if let Some(text) = context_map.get(&r.chunk.location()) {
            println!("--- context for {} ---", r.chunk.location());
            println!("{}", text.trim_end());
            println!();
        }
    }
}

fn truncate_line(line: &str, max_len: usize) -> String {
    let trimmed = line.trim();
    if trimmed.len() <= max_len {
        return trimmed.to_string();
    }
    let s: String = trimmed.chars().take(max_len - 3).collect();
    format!("{s}...")
}

fn print_json_stripped(results: &[SearchResult]) {
    println!(
        "{}",
        serde_json::to_string(&stripped_results(results)).unwrap_or_else(|_| "[]".to_string())
    );
}

/// Same projection as `--json --strip`, split out so the multi-query JSONL
/// path can offer identical bodies without duplicating the strip rules.
fn stripped_results(results: &[SearchResult]) -> Vec<SearchResult> {
    results
        .iter()
        .map(|r| {
            let lang = r.chunk.language.as_deref();
            let mut chunk = semble::types::Chunk::new(
                smart_strip(&r.chunk.content, lang),
                r.chunk.file_path.clone(),
                r.chunk.start_line,
                r.chunk.end_line,
                r.chunk.language.clone(),
            );
            // zg-style symbol summary for agents: keep the declaration names,
            // their lines and the scope chain (small), drop the bulky
            // `calls`/`bases` lists.
            chunk.symbols = r.chunk.symbols.clone();
            chunk.symbol_lines = r.chunk.symbol_lines.clone();
            chunk.scope = r.chunk.scope.clone();
            SearchResult {
                chunk,
                score: r.score,
                match_lines: r.match_lines.clone(),
                channels: r.channels.clone(),
                expansion: r.expansion,
            }
        })
        .collect()
}

fn print_json(results: &[SearchResult]) {
    println!(
        "{}",
        serde_json::to_string(results).unwrap_or_else(|_| "[]".to_string())
    );
}

fn resolve_scope(
    content: &Option<String>,
    include_text_files: bool,
) -> semble::file_walker::ContentScope {
    // Explicit --content wins; the legacy boolean keeps its old meaning.
    // Default is All: docs/config files enter the index at NON_CODE_PENALTY,
    // so code queries stay code-biased while artifact-intent queries
    // ("升级脚本在哪") can surface them via the intent boost in penalties.
    match content.as_deref() {
        Some("code") => semble::file_walker::ContentScope::Code,
        Some("docs") => semble::file_walker::ContentScope::Docs,
        _ if include_text_files => semble::file_walker::ContentScope::All,
        _ => semble::file_walker::ContentScope::All,
    }
}

fn build_index(path: &str, include_text_files: bool, model: Option<&str>) -> SembleIndex {
    build_index_scoped(path, resolve_scope(&None, include_text_files), model)
}

fn build_index_scoped(
    path: &str,
    scope: semble::file_walker::ContentScope,
    model: Option<&str>,
) -> SembleIndex {
    // Fail fast on bad roots before the encoder/model is paid for. Git URLs
    // resolve to a clone later (from_git), so the filesystem checks here do
    // not apply to them - validating them as local paths made from_git
    // unreachable from the CLI.
    if !semble::utils::is_git_url(path) {
        if let Err(message) = semble::utils::validate_root(std::path::Path::new(path)) {
            eprintln!("error: {message}");
            process::exit(2);
        }
    }
    let timing = std::env::var_os("SEMBLE_RS_TIMING").is_some();
    let started = std::time::Instant::now();
    let encoder = model.map(|m| {
        StaticEncoder::load(Some(m)).unwrap_or_else(|e| {
            eprintln!("Failed to load model {m:?}: {e}");
            process::exit(1);
        })
    });
    if timing {
        eprintln!(
            "[semble_rs timing] encoder_load={}ms",
            started.elapsed().as_millis()
        );
    }
    let result = if is_git_url(path) {
        SembleIndex::from_git(path, None, encoder, None, None, scope)
    } else {
        SembleIndex::from_path(path, encoder, None, None, scope)
    };

    match result {
        Ok(idx) => {
            if timing {
                eprintln!(
                    "[semble_rs timing] build_index_total={}ms",
                    started.elapsed().as_millis()
                );
            }
            idx
        }
        Err(e) => {
            eprintln!("Error: {e:?}");
            process::exit(1);
        }
    }
}
