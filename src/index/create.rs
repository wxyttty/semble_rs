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

    for file_path in &files {
        let metadata = match file_path.metadata() {
            Ok(m) => m,
            Err(_) => continue,
        };
        if metadata.len() > MAX_FILE_BYTES {
            continue;
        }
        let source = match std::fs::read_to_string(file_path) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let language = language_for_path(file_path);
        let chunk_path = file_path
            .strip_prefix(display_root)
            .unwrap_or(file_path)
            .to_string_lossy()
            .to_string();
        chunks.extend(chunk_source(&source, &chunk_path, language));

        if let Some(lang) = language {
            graph.add_file(&chunk_path, &source, lang);
        }
    }

    if chunks.is_empty() {
        bail!("No supported files found under {}", path.display());
    }

    graph.resolve_dependencies();
    if timing {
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
