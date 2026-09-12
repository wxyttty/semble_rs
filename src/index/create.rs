use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};

use crate::bm25::Bm25Index;
use crate::chunking::chunk_source;
use crate::encoder::StaticEncoder;
use crate::file_walker::{
    filter_extensions_scoped, language_for_path, max_bytes_for_path, walk_files,
    walk_files_scoped,
};
use crate::graph::DependencyGraph;
use crate::tokens::tokenize;
use crate::types::Chunk;

/// One-line identity header prepended to a chunk's embedding input so the
/// static model sees its structural role (file path + declared symbol even
/// when the body is short). Returns `None` for doc-ish chunks where the
/// header would dilute the prose.
pub(crate) fn embedding_header(chunk: &Chunk) -> String {
    let path = &chunk.file_path;
    let symbol = chunk.symbols.first().map(|s| s.as_str()).unwrap_or("");
    // v2: scope chain first (structural position), then declaration. Both
    // segments are optional - top-level chunks and doc files degrade to the
    // shorter forms.
    match (chunk.scope.as_deref(), symbol) {
        (Some(scope), sym) if !sym.is_empty() => {
            format!("// {path} | {scope} | defines: {sym}")
        }
        (Some(scope), _) => format!("// {path} | {scope}"),
        (None, sym) if !sym.is_empty() => format!("// {path} | defines: {sym}"),
        (None, _) => format!("// {path}"),
    }
}

/// Rule-based file descriptions (BCE filedesc.go): for enumerable ecosystem
/// file types the bridge sentence between a natural-language query and the
/// file is fully determined by the file name — no model needed. Injected
/// into the BM25 document only (not the embedding input, which would
/// invalidate every cached vector) so "npm manifest" / "依赖清单" style
/// queries can reach package.json & co, whose content shares no surface
/// tokens with the question. The text is matchable vocabulary, unlike the
/// measured-negative `sym:`-style prefixes below; without a query match it
/// contributes nothing.
fn file_description(path: &str) -> Option<&'static str> {
    // Hot loop (per chunk at BM25 build): resolve the switch once.
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| {
        std::env::var("SEMBLE_FILE_DESC").ok().as_deref() != Some("off")
    }) {
        return None;
    }
    let base = path.rsplit('/').next().unwrap_or(path).to_ascii_lowercase();
    const BY_NAME: &[(&str, &str)] = &[
        ("package.json", "npm package manifest: project metadata, dependencies and scripts"),
        ("package-lock.json", "npm lockfile: resolved dependency versions"),
        ("go.mod", "Go module definition: module path and dependency requirements"),
        ("go.sum", "Go module checksums for dependency verification"),
        ("cargo.toml", "Rust crate manifest: package metadata and dependencies"),
        ("cargo.lock", "Rust lockfile: resolved dependency versions"),
        ("pyproject.toml", "Python project manifest: build system, dependencies and tool configuration"),
        ("requirements.txt", "Python dependency list"),
        ("poetry.lock", "Python Poetry lockfile: resolved dependency versions"),
        ("composer.json", "PHP Composer manifest: package metadata and dependencies"),
        ("pom.xml", "Maven project manifest: modules, dependencies and build plugins"),
        ("build.gradle", "Gradle build script: dependencies and build configuration"),
        ("build.gradle.kts", "Gradle Kotlin build script: dependencies and build configuration"),
        ("settings.gradle", "Gradle settings: project modules"),
        ("settings.gradle.kts", "Gradle Kotlin settings: project modules"),
        ("gemfile", "Ruby gem dependency manifest"),
        ("mix.exs", "Elixir Mix project manifest"),
        ("makefile", "Make build and task automation targets"),
        ("justfile", "Just task runner recipes"),
        ("dockerfile", "container image build instructions"),
        ("docker-compose.yml", "multi-container orchestration configuration"),
        ("compose.yaml", "multi-container orchestration configuration"),
        ("compose.yml", "multi-container orchestration configuration"),
        (".env.example", "environment variable template listing required configuration"),
        ("nginx.conf", "Nginx web server configuration"),
        ("application.yml", "application runtime configuration: profiles, service wiring, timeouts"),
        ("application.yaml", "application runtime configuration: profiles, service wiring, timeouts"),
        ("application.properties", "application runtime configuration: profiles, service wiring, timeouts"),
        ("bootstrap.yml", "application bootstrap configuration: config server, registry"),
        ("bootstrap.yaml", "application bootstrap configuration: config server, registry"),
        ("bootstrap.properties", "application bootstrap configuration: config server, registry"),
        ("tsconfig.json", "TypeScript compiler configuration"),
        ("readme.md", "project overview and usage documentation"),
        ("readme", "project overview and usage documentation"),
        ("changelog.md", "release change history"),
    ];
    if let Some((_, desc)) = BY_NAME.iter().find(|(name, _)| *name == base) {
        return Some(desc);
    }
    // Spring Boot entry points carry the framework wiring annotations that
    // state the architecture outright.
    if base.ends_with("application.java") {
        return Some("Spring Boot application entry point: framework wiring and service configuration");
    }
    if base.starts_with("tsconfig") {
        return Some("TypeScript compiler configuration");
    }
    None
}

pub(crate) fn enrich_for_bm25_for_cache(chunk: &Chunk) -> String {
    // Structured header (language / declared symbols / called names), in the
    // spirit of upstream elastic semantic-code-search-indexer's
    // `prepareSemanticText`: give BM25 a metadata channel so natural-language
    // queries can reach chunks whose code implements them even when the
    // surface tokens differ.
    // Meta-header injection (lang:/sym:/call: prefixes, elastic
    // semantic-code-search-indexer style) was measured on jcfx-zh: -0.7pt.
    // The header dilutes content-term weight without adding matchable signal,
    // since queries rarely contain "sym:"-style tokens. Kept as documentation;
    // do not re-enable without a query-side counterpart.
    let _ = &chunk.symbols;
    let _ = &chunk.calls;

    let path = Path::new(&chunk.file_path);
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let dir_parts: Vec<&str> = path
        .parent()
        .map(|p| {
            p.components()
                .filter_map(|c| {
                    let s = c.as_os_str().to_str()?;
                    if s == "." || s == "/" {
                        None
                    } else {
                        Some(s)
                    }
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let dir_text: String = dir_parts
        .iter()
        .rev()
        .take(3)
        .rev()
        .cloned()
        .collect::<Vec<_>>()
        .join(" ");
    // Known manifest/config basenames get their bridge sentence prepended so
    // natural-language queries meet them in the lexical channel; everything
    // else keeps the exact historical document shape.
    match file_description(&chunk.file_path) {
        Some(desc) => format!("{desc} {} {stem} {stem} {dir_text}", chunk.content),
        None => format!("{} {stem} {stem} {dir_text}", chunk.content),
    }
}

/// Work produced for one file: its chunks plus an optional graph node
/// (`None` when the file has no grammar or graph building is skipped).
struct FileWork {
    chunks: Vec<Chunk>,
    node: Option<(String, crate::graph::FileNode)>,
    io_ms: u128,
    /// Parse + chunk + symbol extraction + graph-node build (one shared tree).
    parse_ms: u128,
}

pub(crate) fn process_one_file(
    file_path: &std::path::Path,
    display_root: &std::path::Path,
    skip_chunks: bool,
    skip_graph: bool,
) -> Option<FileWork> {
    let io_started = Instant::now();
    let metadata = file_path.metadata().ok()?;
    // Prose gets a raised cap (see file_walker::max_bytes_for_path); a file
    // still over its cap is refused silently here, which is why the index
    // reports the refused count next to its freshness on every search.
    if metadata.len() > max_bytes_for_path(file_path) {
        return Some(FileWork {
            chunks: Vec::new(),
            node: None,
            io_ms: io_started.elapsed().as_millis(),
            parse_ms: 0,
        });
    }
    let source = match std::fs::read_to_string(file_path) {
        Ok(s) => s,
        Err(_) => return None,
    };
    let io_ms = io_started.elapsed().as_millis();
    // Git 同款 NUL 字节信号判二进制。白名单扩展名挡不住内容为二进制的
    // 文件（损坏文件 / 扩展名误标的产物）；lossy 读入后照常切块会索引出
    // 纯噪声 chunk。与 oversize 同形态返回空 work，保持 walk 计数一致。
    if source.contains('\0') {
        return Some(FileWork {
            chunks: Vec::new(),
            node: None,
            io_ms,
            parse_ms: 0,
        });
    }

    let parse_started = Instant::now();
    let language = language_for_path(file_path);
    let chunk_path = file_path
        .strip_prefix(display_root)
        .unwrap_or(file_path)
        .to_string_lossy()
        .to_string();

    // A single parse feeds both the chunker and the dependency graph.
    let tree = language.and_then(|lang| crate::chunking::parse_source(&source, lang));
    let mut chunks = Vec::new();
    let mut node = None;
    match (&tree, language) {
        (Some(tree), Some(lang)) if !skip_chunks => {
            chunks.extend(crate::chunking::chunk_from_tree_root(
                &source,
                &chunk_path,
                language,
                &tree.root_node(),
                lang,
            ));
            if !skip_graph {
                node = Some((
                    chunk_path.clone(),
                    crate::graph::build_file_node(&chunk_path, &source, lang, &tree.root_node()),
                ));
            }
        }
        _ => {
            if !skip_chunks {
                chunks.extend(chunk_source(&source, &chunk_path, language));
            }
            if !skip_graph {
                if let Some(lang) = language {
                    // No shared tree on this path; add_file parses its own.
                    let mut local_graph = crate::graph::DependencyGraph::new();
                    local_graph.add_file(&chunk_path, &source, lang);
                    if let Some(file_node) = local_graph.files.get(&chunk_path) {
                        node = Some((chunk_path.clone(), file_node.clone()));
                    }
                }
            }
        }
    }
    let parse_ms = parse_started.elapsed().as_millis();

    Some(FileWork {
        chunks,
        node,
        io_ms,
        parse_ms,
    })
}

/// Parallel per-chunk tokenization for BM25 document construction.
#[derive(Debug, Default)]
pub(crate) struct StampDiff {
    pub removed: Vec<String>,
    pub modified: Vec<String>,
    pub added: Vec<String>,
}

pub(crate) fn diff_file_stamps(
    old: &[crate::index::cache::FileStamp],
    new: &[crate::index::cache::FileStamp],
) -> StampDiff {
    use std::collections::HashMap;
    let mut diff = StampDiff::default();
    let old_map: HashMap<&str, (u64, u128)> = old
        .iter()
        .map(|f| (f.relative_path.as_str(), (f.size, f.modified_nanos)))
        .collect();
    for stamp in new {
        match old_map.get(stamp.relative_path.as_str()) {
            Some(&(size, nanos)) if size == stamp.size && nanos == stamp.modified_nanos => {}
            Some(_) => diff.modified.push(stamp.relative_path.clone()),
            None => diff.added.push(stamp.relative_path.clone()),
        }
    }
    for f in old {
        if !new.iter().any(|n| n.relative_path == f.relative_path) {
            diff.removed.push(f.relative_path.clone());
        }
    }
    diff
}

/// Freshly-built sidecar contents from an incremental refresh, to persist
/// alongside the patched payload by the caller.
pub(crate) struct RefreshSidecars {
    pub flat_embeddings: Vec<f32>,
    pub reused_rows: usize,
}

/// Patch a cached index in place for a changed file set. Unchanged files keep
/// their chunks verbatim and their embedding rows are copied byte-for-byte;
/// only added/modified files are re-parsed and re-encoded. An agent editing a
/// handful of files between queries re-encodes a handful of chunks instead of
/// the whole repository.
///
/// On any internal inconsistency (missing sidecar rows, dimension drift) the
/// caller falls back to a full rebuild.
pub(crate) fn apply_incremental_refresh(
    root: &Path,
    display_root: &Path,
    cache_path: &Path,
    payload: &mut crate::index::cache::CachedIndex,
    new_stamp: &[crate::index::cache::FileStamp],
    diff: &StampDiff,
    encoder: &StaticEncoder,
    timing: bool,
) -> Result<RefreshSidecars> {
    use std::collections::{HashMap, HashSet};

    let started = Instant::now();
    // embedding_count is the ELEMENT count (rows * dim), matching the cache
    // writer and the sidecar's byte-length check.
    let dim = payload.embedding_dim;
    if dim == 0 || payload.embedding_count != payload.chunks.len() * dim {
        bail!("incremental refresh needs consistent cached rows");
    }

    // Old rows in original order, parallel to the stored flat embeddings.
    let mut old_by_path: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, c) in payload.chunks.iter().enumerate() {
        old_by_path.entry(c.file_path.as_str()).or_default().push(i);
    }

    let dirty: HashSet<&str> = diff
        .modified
        .iter()
        .chain(diff.added.iter())
        .map(|s| s.as_str())
        .collect();

    // New chunk list with per-chunk reuse plan.
    let mut new_chunks: Vec<Chunk> = Vec::with_capacity(payload.chunks.len());
    let mut reuse_plan: Vec<Option<usize>> = Vec::with_capacity(payload.chunks.len());
    for stamp in new_stamp {
        let path = stamp.relative_path.as_str();
        if dirty.contains(path) || diff.removed.iter().any(|r| r == path) {
            continue;
        }
        if let Some(rows) = old_by_path.get(path) {
            for &row in rows {
                new_chunks.push(payload.chunks[row].clone());
                reuse_plan.push(Some(row));
            }
        }
    }

    let mut graph_updates: Vec<(String, crate::graph::FileNode)> = Vec::new();
    for file in diff.modified.iter().chain(diff.added.iter()) {
        let absolute = root.join(file);
        if let Some(work) = process_one_file(&absolute, display_root, false, false) {
            for c in work.chunks {
                reuse_plan.push(None);
                new_chunks.push(c);
            }
            if let Some(node_pair) = work.node {
                graph_updates.push(node_pair);
            }
        }
    }

    // Graph patch: drop stale nodes, add refreshed ones, then one resolve pass.
    for path in diff.removed.iter().chain(diff.modified.iter()) {
        payload.graph.remove_file(path);
    }
    for (path, node) in graph_updates {
        payload.graph.files.insert(path, node);
    }
    payload.graph.resolve_dependencies();

    // Embedding assembly: copy reused rows, batch-encode the rest.
    let reused_rows = reuse_plan.iter().filter(|p| p.is_some()).count();
    let encode_indices: Vec<(usize, usize)> = {
        let mut next_encoded = payload.embedding_count;
        let mut pairs = Vec::new();
        for (idx, plan) in reuse_plan.iter().enumerate() {
            if plan.is_none() {
                pairs.push((idx, next_encoded));
                next_encoded += 1;
            }
        }
        pairs
    };
    let total_rows = new_chunks.len();
    let _ = timing;
    let encode_texts: Vec<String> = encode_indices
        .iter()
        .map(|(idx, _)| new_chunks[*idx].content.clone())
        .collect();
    // Batch-encode chunks without a reusable row; keyed by new chunk index.
    // Same embedding-input prep as the cold path (minify + identity header)
    // so fresh rows match cached rows byte-for-byte under shared settings.
    let mut fresh_encoded: HashMap<usize, Vec<f32>> = HashMap::new();
    {
        let pending: Vec<usize> = reuse_plan
            .iter()
            .enumerate()
            .filter(|(_, plan)| plan.is_none())
            .map(|(i, _)| i)
            .collect();
        if !pending.is_empty() {
            let texts: Vec<String> = pending
                .iter()
                .map(|&i| {
                    let header = std::env::var_os("SEMBLE_EMBED_HEADER").is_none_or(|v| v != "off")
                        .then(|| embedding_header(&new_chunks[i]));
                    crate::encoder::embedding_input(&new_chunks[i].content, header.as_deref())
                })
                .collect();
            let matrix = encoder.encode_batch(&texts)?;
            for (row, &idx) in matrix.rows().into_iter().zip(pending.iter()) {
                fresh_encoded.insert(idx, row.iter().copied().collect());
            }
        }
    }

    // Old rows in original order, parallel to the stored flat sidecar.
    let old_flat: Vec<f32> = match crate::index::cache::load_embeddings_raw(
        &crate::index::cache::embeddings_sidecar_path(cache_path),
        payload.embedding_count,
        dim,
    ) {
        Some(values) => values,
        None => bail!("incremental refresh: embeddings sidecar unreadable"),
    };

    // Assemble the flat matrix in the NEW row order.
    let mut flat: Vec<f32> = Vec::with_capacity(total_rows * dim);
    for (idx, plan) in reuse_plan.iter().enumerate() {
        match plan {
            Some(row) => flat.extend_from_slice(&old_flat[row * dim..(row + 1) * dim]),
            None => flat.extend_from_slice(&fresh_encoded[&idx]),
        }
    }
    if timing {
        eprintln!(
            "[semble_rs timing] incremental_parse_encode={}ms rows {} -> {} (reused {}, encoded {})",
            started.elapsed().as_millis(),
            payload.embedding_count,
            total_rows,
            reused_rows,
            encode_texts.len()
        );
    }

    // BM25 rebuild: streaming tokenization + index construction, persisted in
    // the binary format the warm loader reads.
    let bm25_started = Instant::now();
    let bm25_index = crate::bm25::Bm25Index::build_streaming(new_chunks.len(), |i| {
        crate::tokens::tokenize(&enrich_for_bm25_for_cache(&new_chunks[i]))
    });
    let _ = bm25_index.save_binary(&crate::index::cache::bm25_sidecar_path(cache_path));
    if timing {
        eprintln!(
            "[semble_rs timing] incremental_bm25_tokenize={}ms",
            bm25_started.elapsed().as_millis()
        );
    }

    payload.chunks = new_chunks;
    // Element count (rows * dim), matching the sidecar's byte-length check.
    payload.embedding_count = total_rows * dim;
    payload.embedding_dim = dim;
    payload.files = new_stamp.to_vec();
    Ok(RefreshSidecars {
        flat_embeddings: flat,
        reused_rows,
    })
}

/// Mine a CJK-bigram -> Latin-token co-occurrence table from the indexed
/// chunks. Chinese business terms live in comments next to the identifiers
/// that implement them, so the corpus is its own translation dictionary -
/// no external model required. Per bigram only the strongest Latin partners
/// are kept; bigrams spread across the repo and partners living in most
/// files are dropped as generic vocabulary.
pub(crate) fn build_cjk_expansion(
    chunks: &[Chunk],
    max_partners: usize,
    min_count: usize,
) -> Vec<(String, Vec<String>)> {
    use std::collections::HashMap;

    #[derive(Default)]
    struct Cell {
        counts: HashMap<String, usize>,
        files: usize,
    }

    let mut cells: HashMap<String, Cell> = HashMap::new();
    let mut latin_files: HashMap<String, usize> = HashMap::new();

    for chunk in chunks {
        let bigrams = crate::tokens::cjk_bigrams_of(&chunk.content);
        if bigrams.is_empty() {
            continue;
        }
        let mut seen_bigrams: HashSet<String> = HashSet::new();
        let mut local_latin: HashSet<String> = HashSet::new();
        for name in chunk.symbols.iter().chain(chunk.calls.iter()) {
            for part in crate::tokens::split_identifier(name) {
                if part.chars().count() >= 3 {
                    local_latin.insert(part);
                }
            }
        }
        for token in tokenize(&chunk.content) {
            if token.is_ascii() && token.chars().count() >= 3 {
                local_latin.insert(token);
            }
        }
        for bg in &bigrams {
            if !seen_bigrams.insert(bg.clone()) {
                continue;
            }
            let cell = cells.entry(bg.clone()).or_default();
            cell.files += 1;
            for latin in &local_latin {
                *cell.counts.entry(latin.clone()).or_default() += 1;
            }
        }
        for latin in &local_latin {
            *latin_files.entry(latin.clone()).or_default() += 1;
        }
    }

    let total_files = chunks.len().max(1);
    let mut table: Vec<(String, Vec<String>)> = Vec::new();
    for (bigram, cell) in cells {
        if cell.files * 10 > total_files {
            continue;
        }
        // Lift ranking, not raw co-occurrence: an app's ambient vocabulary
        // ("codex", "switch") co-occurs with EVERY bigram in a domain repo
        // and would wall-paper every partner list at count rank, burying the
        // domain word ("tray" ← 托盘) past the query-side take(2) (measured:
        // tray ranked #5 behind app/codex/switch/claude). Lift = share of the
        // partner's own files that contain the bigram — "tray" files nearly
        // always mention 托盘, "codex" files almost never do.
        let mut ranked: Vec<(f64, usize, String)> = cell
            .counts
            .iter()
            // df >= 2 floor: a token mined from a single file
            // ("currentcontrolset" from one Windows-registry comment) lifts to
            // 1.0 by construction and pollutes every projection it joins with
            // one-off noise (measured: cc-switch collapsed -31 pts with df=1
            // partners leading). A domain partner must recur across files.
            .filter(|(latin, count)| {
                **count >= min_count
                    && latin_files.get(latin.as_str()).copied().unwrap_or(0) >= 2
                    && latin_files.get(latin.as_str()).copied().unwrap_or(0) * 5
                        <= total_files
            })
            .map(|(latin, count)| {
                let df = latin_files.get(latin.as_str()).copied().unwrap_or(0).max(1);
                ((*count as f64) / (df as f64), *count, latin.clone())
            })
            .collect();
        ranked.sort_unstable_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        ranked.truncate(max_partners);
        if !ranked.is_empty() {
            table.push((bigram, ranked.into_iter().map(|(_, _, l)| l).collect()));
        }
    }
    table.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    table
}

pub fn create_index_from_path(
    path: &Path,
    encoder: &StaticEncoder,
    extensions: Option<&HashSet<String>>,
    ignore: Option<&HashSet<String>>,
    content_scope: crate::file_walker::ContentScope,
    display_root: &Path,
) -> Result<(
    Bm25Index,
    ndarray::Array2<f32>,
    Vec<Chunk>,
    DependencyGraph,
    Vec<(String, Vec<String>)>,
)> {
    let timing = std::env::var_os("SEMBLE_RS_TIMING").is_some();
    let started = Instant::now();
    let files = if extensions.is_some() {
        let exts = filter_extensions_scoped(extensions, content_scope);
        walk_files(path, &exts, ignore)
    } else {
        walk_files_scoped(path, content_scope, ignore)
    };
    if timing {
        eprintln!(
            "[semble_rs timing] walk_files={}ms files={}",
            started.elapsed().as_millis(),
            files.len()
        );
    }

    let mut chunks: Vec<Chunk> = Vec::new();
    let mut graph = DependencyGraph::new();
    let loop_started = Instant::now();
    const SLOW_FILE_MS: u128 = 50;

    // Files are parsed on worker threads (one tree-sitter Parser per call,
    // contiguous slices so concatenation keeps file order deterministic);
    // graph nodes are built per-thread and merged single-threaded after.
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 16);
    let skip_chunks_env = std::env::var_os("SEMBLE_RS_SKIP_CHUNKS").is_some();
    let skip_graph_env = std::env::var_os("SEMBLE_RS_SKIP_GRAPH").is_some();

    #[derive(Default)]
    struct LoopStats {
        parse_ms: u128,
        graph_ms: u128,
        io_ms: u128,
        slow: Vec<(u128, String)>,
    }

    impl LoopStats {
        fn absorb_pair(
            parse_ms: &mut u128,
            graph_ms: &mut u128,
            io_ms: &mut u128,
            slow_files: &mut Vec<(u128, String)>,
            other: &mut LoopStats,
        ) {
            *parse_ms += other.parse_ms;
            *graph_ms += other.graph_ms;
            *io_ms += other.io_ms;
            slow_files.append(&mut other.slow);
        }
    }

    let slice_size = files.len().div_ceil(workers).max(1);
    let mut parse_ms: u128 = 0;
    let mut graph_ms: u128 = 0;
    let mut io_ms: u128 = 0;
    let mut slow_files: Vec<(u128, String)> = Vec::new();
    let mut file_nodes: Vec<(String, crate::graph::FileNode)> = Vec::new();

    let merged: Vec<(Vec<Chunk>, Vec<(String, crate::graph::FileNode)>, LoopStats)> =
        std::thread::scope(|scope| {
            files
                .chunks(slice_size)
                .map(|slice| {
                    scope.spawn(move || {
                        let mut local_chunks: Vec<Chunk> = Vec::new();
                        let mut local_nodes: Vec<(String, crate::graph::FileNode)> = Vec::new();
                        let mut stats = LoopStats::default();
                        for file_path in slice {
                            if let Some(work) = process_one_file(
                                file_path,
                                display_root,
                                skip_chunks_env,
                                skip_graph_env,
                            ) {
                                let FileWork {
                                    chunks: file_chunks,
                                    node,
                                    io_ms,
                                    parse_ms,
                                } = work;
                                local_chunks.extend(file_chunks);
                                if let Some(node) = node {
                                    local_nodes.push(node);
                                }
                                stats.io_ms += io_ms;
                                stats.parse_ms += parse_ms;
                                if parse_ms > SLOW_FILE_MS {
                                    stats.slow.push((parse_ms, file_path.display().to_string()));
                                }
                            }
                        }
                        (local_chunks, local_nodes, stats)
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().expect("index worker panicked"))
                .collect()
        });

    for (chunks_part, nodes_part, stats) in merged {
        chunks.extend(chunks_part);
        file_nodes.extend(nodes_part);
        let mut other = stats;
        LoopStats::absorb_pair(
            &mut parse_ms,
            &mut graph_ms,
            &mut io_ms,
            &mut slow_files,
            &mut other,
        );
    }
    let node_count = file_nodes.len();
    graph.insert_file_nodes(file_nodes);
    if timing {
        eprintln!(
            "[semble_rs timing] file_loop_total={}ms",
            loop_started.elapsed().as_millis()
        );
        eprintln!(
            "[semble_rs timing] chunk_parse={}ms graph_nodes={} io={}ms slow_files={}",
            parse_ms,
            node_count,
            io_ms,
            slow_files.len()
        );
    }

    if chunks.is_empty() {
        bail!("No supported files found under {}", path.display());
    }

    let resolve_started = Instant::now();
    graph.resolve_dependencies();
    if timing {
        eprintln!(
            "[semble_rs timing] graph_resolve_deps={}ms",
            resolve_started.elapsed().as_millis()
        );
        eprintln!(
            "[semble_rs timing] parse_chunks_graph={}ms chunks={}",
            started.elapsed().as_millis(),
            chunks.len()
        );
    }

    // Borrow chunk contents for encoding: no full-corpus text clone.
    if timing {
        eprintln!(
            "[semble_rs mem] after_chunks peak={:.0}MB",
            crate::peak_rss_mb()
        );
    }
    // Raw, un-normalized embeddings: normalization belongs to SemanticIndex
    // alone so cached and freshly built indexes behave identically.
    // Embedding input is minified (+ optional identity header), never the
    // display content - the static model's token window is used for semantic
    // tokens, not indentation noise. Gated by SEMBLE_EMBED_MINIFY/HEADER.
    let refs: Vec<String> = chunks
        .iter()
        .map(|c| {
            let header = std::env::var_os("SEMBLE_EMBED_HEADER").is_none_or(|v| v != "off")
                .then(|| embedding_header(c));
            crate::encoder::embedding_input(&c.content, header.as_deref())
        })
        .collect();
    let refs: Vec<&str> = refs.iter().map(|s| s.as_str()).collect();
    let raw_embeddings = encoder
        .encode_batch_refs(&refs)
        .context("Failed to encode chunks")?;
    drop(refs);
    if timing {
        eprintln!(
            "[semble_rs mem] after_encode ms={} peak={:.0}MB",
            started.elapsed().as_millis(),
            crate::peak_rss_mb()
        );
    }

    let new_started = Instant::now();
    let bm25_index = Bm25Index::build_streaming(chunks.len(), |i| {
        crate::tokens::tokenize(&enrich_for_bm25_for_cache(&chunks[i]))
    });
    if timing {
        eprintln!(
            "[semble_rs timing] bm25_streaming_total={}ms",
            new_started.elapsed().as_millis()
        );
        eprintln!(
            "[semble_rs mem] after_bm25_new peak={:.0}MB",
            crate::peak_rss_mb()
        );
    }

    // Corpus-mined CJK translation table; empty for repos without CJK text.
    let cjk_expansion = build_cjk_expansion(&chunks, 5, 2);
    Ok((bm25_index, raw_embeddings, chunks, graph, cjk_expansion))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cjk_expansion_ranks_domain_partner_above_ambient_wallpaper() {
        // "tray" only ever appears with 托盘 (lift 1.0); "codex" co-occurs with
        // 托盘 4 times but lives in 6 files (lift 0.67). Raw count ranking put
        // the wallpaper word first and buried the domain word past the
        // query-side take(2); lift must invert that.
        let mk = |content: &str, symbols: &[&str]| {
            let mut c = Chunk::new(content.to_string(), "f.rs".into(), 1, 4, None);
            c.symbols = symbols.iter().map(|s| s.to_string()).collect();
            c
        };
        let mut chunks = Vec::new();
        // 2 tray chunks: 托盘 comment + tray symbols (count 2, df 2, lift 1.0).
        chunks.push(mk("// 托盘菜单管理模块\nfn tray_menu() {}", &["tray_menu"]));
        chunks.push(mk("// 系统托盘图标更新\nfn tray_icon() {}", &["tray_icon"]));
        // 4 chunks: 托盘 comment + the ambient "codex" symbol — count 4 but
        // df 12 (8 more codex files never mention 托盘) → lift 0.33.
        for _ in 0..4 {
            chunks.push(mk("// 托盘配置说明\nfn codex_thing() {}", &["codex"]));
        }
        for _ in 0..8 {
            chunks.push(mk("// 普通说明\nfn codex_misc() {}", &["codex"]));
        }
        // Filler keeps 托盘 under the 10% commonness gate (6*10=60 <= total)
        // and codex under the 20% df cap (12*5=60 <= 62): 62 chunks total.
        for _ in 0..48 {
            chunks.push(mk("// 常规代码注释\nfn filler() {}", &["filler"]));
        }
        let table = build_cjk_expansion(&chunks, 5, 2);
        let partners = table
            .iter()
            .find(|(bg, _)| bg == "托盘")
            .map(|(_, p)| p)
            .expect("托盘 bigram must be mined");
        assert!(
            partners.iter().position(|p| p == "tray").is_some(),
            "domain partner must survive mining: {partners:?}"
        );
        assert!(
            !partners.contains(&"codex".to_string())
                || partners.iter().position(|p| p == "tray")
                    < partners.iter().position(|p| p == "codex"),
            "tray must rank above the higher-count wallpaper word: {partners:?}"
        );
    }

    #[test]
    fn nul_byte_content_is_admitted_as_empty_work() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("binary.json");
        std::fs::write(&path, b"{\"key\": \"value\x00truncated\"}").expect("write");
        let work = process_one_file(&path, dir.path(), false, false)
            .expect("oversize/binary files still produce FileWork");
        assert!(
            work.chunks.is_empty() && work.node.is_none(),
            "NUL-containing file must not produce chunks or graph nodes"
        );
    }

    #[test]
    fn plain_json_still_chunks() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("plain.json");
        std::fs::write(&path, "{\"key\": \"value\"}").expect("write");
        let work = process_one_file(&path, dir.path(), false, false).expect("work");
        assert!(
            !work.chunks.is_empty(),
            "plain JSON must keep chunking unchanged"
        );
    }
}
