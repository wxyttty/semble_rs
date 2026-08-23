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
    let mut parse_ms: u128 = 0;
    let mut graph_ms: u128 = 0;
    let mut io_ms: u128 = 0;
    let mut pre_ms: u128 = 0;
    let mut extend_ms: u128 = 0;
    let loop_started = Instant::now();
    const SLOW_FILE_MS: u128 = 50;

    for file_path in &files {
        let io_started = Instant::now();
        let metadata = match file_path.metadata() {
            Ok(m) => m,
            Err(_) => continue,
        };
        if metadata.len() > MAX_FILE_BYTES {
            io_ms += io_started.elapsed().as_millis();
            continue;
        }
        let read_started = io_started;
        let source = match std::fs::read_to_string(file_path) {
            Ok(s) => s,
            Err(_) => continue,
        };
        io_ms += read_started.elapsed().as_millis();
        let skip_chunks = std::env::var_os("SEMBLE_RS_SKIP_CHUNKS").is_some();
        let file_started = Instant::now();
        let language = language_for_path(file_path);
        let chunk_path = file_path
            .strip_prefix(display_root)
            .unwrap_or(file_path)
            .to_string_lossy()
            .to_string();
        // One parse per file feeds both the chunker and the dependency graph;
        // parsing twice was ~40% of cold index time.
        let tree = language.and_then(|lang| crate::chunking::parse_source(&source, lang));
        match (&tree, language) {
            (Some(tree), Some(lang)) if !skip_chunks => {
                chunks.extend(crate::chunking::chunk_from_tree_root(
                    &source,
                    &chunk_path,
                    language,
                    &tree.root_node(),
                    lang,
                ));
                if std::env::var_os("SEMBLE_RS_SKIP_GRAPH").is_none() {
                    graph.add_file_node(&chunk_path, &source, lang, &tree.root_node());
                }
            }
            _ => {
                if !skip_chunks {
                    chunks.extend(chunk_source(&source, &chunk_path, language));
                }
                if let Some(lang) = language {
                    if std::env::var_os("SEMBLE_RS_SKIP_GRAPH").is_none() {
                        graph.add_file(&chunk_path, &source, lang);
                    }
                }
            }
        }
        let file_elapsed = file_started.elapsed().as_millis();
        if file_elapsed > SLOW_FILE_MS {
            eprintln!(
                "[semble_rs timing] slow_file={}ms {}",
                file_elapsed,
                file_path.display()
            );
        }
        parse_ms += file_elapsed;
    }
    if timing {
        eprintln!(
            "[semble_rs timing] file_loop_total={}ms",
            loop_started.elapsed().as_millis()
        );
        eprintln!(
            "[semble_rs timing] chunk_parse={}ms vec_extend={}ms graph_add={}ms io={}ms",
            parse_ms, extend_ms, graph_ms, io_ms,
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

    let bm25_docs: Vec<Vec<String>> = chunks
        .iter()
        .map(|chunk| tokenize(&enrich_for_bm25_for_cache(chunk)))
        .collect();
    let bm25_index = Bm25Index::new(&bm25_docs);
    if timing {
        eprintln!(
            "[semble_rs timing] bm25_total={}ms",
            started.elapsed().as_millis()
        );
    }

    Ok((bm25_index, raw_embeddings, chunks, graph))
}
