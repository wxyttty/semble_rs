use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};

use crate::bm25::Bm25Index;
use crate::chunking::chunk_source;
use crate::encoder::StaticEncoder;
use crate::file_walker::{filter_extensions_scoped, language_for_path, walk_files};
use crate::graph::DependencyGraph;
use crate::tokens::tokenize;
use crate::types::Chunk;

const MAX_FILE_BYTES: u64 = 1_000_000;

pub(crate) fn enrich_for_bm25_for_cache(chunk: &Chunk) -> String {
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
    format!("{} {stem} {stem} {dir_text}", chunk.content)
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

fn process_one_file(
    file_path: &std::path::Path,
    display_root: &std::path::Path,
    skip_chunks: bool,
    skip_graph: bool,
) -> Option<FileWork> {
    let io_started = Instant::now();
    let metadata = file_path.metadata().ok()?;
    if metadata.len() > MAX_FILE_BYTES {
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
                node = Some((chunk_path.clone(), crate::graph::build_file_node(&chunk_path, &source, lang, &tree.root_node())));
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

pub fn create_index_from_path(
    path: &Path,
    encoder: &StaticEncoder,
    extensions: Option<&HashSet<String>>,
    ignore: Option<&HashSet<String>>,
    content_scope: crate::file_walker::ContentScope,
    display_root: &Path,
) -> Result<(Bm25Index, ndarray::Array2<f32>, Vec<Chunk>, DependencyGraph)> {
    let timing = std::env::var_os("SEMBLE_RS_TIMING").is_some();
    let started = Instant::now();
    let exts = filter_extensions_scoped(extensions, content_scope);
    let files = walk_files(path, &exts, ignore);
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
                                let FileWork { chunks: file_chunks, node, io_ms, parse_ms } = work;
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
            LoopStats::absorb_pair(&mut parse_ms, &mut graph_ms, &mut io_ms, &mut slow_files, &mut other);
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

    let texts: Vec<String> = chunks.iter().map(|c| c.content.clone()).collect();
    // Raw, un-normalized embeddings: normalization belongs to SemanticIndex
    // alone so cached and freshly built indexes behave identically.
    let raw_embeddings = encoder
        .encode_batch(&texts)
        .context("Failed to encode chunks")?;
    if timing {
        eprintln!(
            "[semble_rs timing] encode_semantic={}ms",
            started.elapsed().as_millis()
        );
    }

    // Tokenization is per-chunk pure work; slice across threads and keep
    // slice order so document ids stay deterministic.
    let tokenize_started = Instant::now();
    let bm25_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 16);
    let tok_slice = chunks.len().div_ceil(bm25_workers).max(1);
    let bm25_docs: Vec<Vec<String>> = std::thread::scope(|scope| {
        let parts: Vec<_> = chunks
            .chunks(tok_slice)
            .map(|slice| {
                scope.spawn(move || {
                    slice
                        .iter()
                        .map(|chunk| tokenize(&enrich_for_bm25_for_cache(chunk)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        parts
            .into_iter()
            .flat_map(|h| h.join().expect("bm25 tokenizer panicked"))
            .collect()
    });
    let tokenize_ms = tokenize_started.elapsed().as_millis();
    let new_started = Instant::now();
    let bm25_index = Bm25Index::new(&bm25_docs);
    if timing {
        eprintln!(
            "[semble_rs timing] bm25_tokenize={}ms bm25_new={}ms",
            tokenize_ms,
            new_started.elapsed().as_millis()
        );
    }
    Ok((bm25_index, raw_embeddings, chunks, graph))
}
