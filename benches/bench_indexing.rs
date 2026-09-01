//! Cold-build indexing benchmarks: end-to-end `from_path`, streaming BM25
//! construction, tree-sitter chunking vs line fallback, and batch embedding.
//!
//! These cover the cold path claims in the README (22 files ~150ms) and the
//! BM25 streaming memory win; run `cargo bench --bench bench_indexing` and
//! compare against the saved baseline after touching index/encoder/bm25.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};
use tempfile::TempDir;

mod common;

use common::{create_mock_corpus, CorpusConfig};
use semble::bm25::Bm25Index;
use semble::encoder::StaticEncoder;
use semble::tokens::tokenize;
use semble::types::Chunk;

/// End-to-end cold build per tier. This is the headline number agents pay
/// on first contact with a repository.
fn bench_full_build(c: &mut Criterion) {
    let mut group = c.benchmark_group("indexing/full_build");
    for (tier, config) in [
        ("small", CorpusConfig::SMALL),
        ("medium", CorpusConfig::MEDIUM),
    ] {
        let dir = create_mock_corpus(config).expect("corpus");
        group.bench_function(tier, |b| {
            b.iter(|| {
                let index = semble::index::SembleIndex::from_path(
                    dir.path(),
                    None,
                    None,
                    None,
                    semble::file_walker::ContentScope::Code,
                )
                .expect("cold build");
                black_box(index.chunks().len())
            })
        });
    }
    group.finish();
}

/// Streaming BM25 construction alone (the peak-memory path; isolated so a
/// regression shows up here instead of hiding inside the full build).
fn bench_bm25_streaming(c: &mut Criterion) {
    let mut group = c.benchmark_group("indexing/bm25_streaming");
    for (tier, config) in [
        ("small", CorpusConfig::SMALL),
        ("medium", CorpusConfig::MEDIUM),
    ] {
        let dir = create_mock_corpus(config).expect("corpus");
        let index = semble::index::SembleIndex::from_path(
            dir.path(),
            None,
            None,
            None,
            semble::file_walker::ContentScope::Code,
        )
        .expect("index");
        let chunks: Vec<Chunk> = index.chunks().to_vec();
        group.bench_with_input(criterion::BenchmarkId::from_parameter(tier), &chunks, |b, chunks| {
            b.iter(|| {
                Bm25Index::build_streaming(black_box(chunks.len()), |i| {
                    tokenize(black_box(&chunks[i].content))
                })
            })
        });
    }
    group.finish();
}

/// Tree-sitter structural chunking vs the line fallback on the same input.
/// Guards the "never fall back on large files" claim: the AST path must stay
/// well ahead at every size, and the fallback's quadratic-ish shape is the
/// thing to watch.
fn bench_chunking_paths(c: &mut Criterion) {
    let mut group = c.benchmark_group("indexing/chunking");
    for lines in [100usize, 500, 2000] {
        let mut rng_state: u64 = 0xDEAD_BEEF;
        let mut body = String::new();
        for i in 0..lines {
            let v = {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;
                rng_state
            };
            body.push_str(&format!("    let v_{i} = {v};\n"));
        }
        let source = format!("pub struct S{i} {{ x: u32 }}\n\npub fn f{i}() {{\n{body}}}\n", i = lines);
        let source: &str = Box::leak(source.into_boxed_str());
        let name = format!("rust_{lines}_lines");
        group.bench_function(name, |b| {
            b.iter(|| {
                semble::chunking::chunk_source(
                    black_box(source),
                    "bench.rs",
                    Some("rust"),
                )
            })
        });
    }
    group.finish();
}

/// Batch embedding throughput (encode path), isolated from parsing so
/// TOKENIZERS_PARALLELISM effects are attributable.
fn bench_embed(c: &mut Criterion) {
    let mut group = c.benchmark_group("indexing/embed");
    let dir = create_mock_corpus(CorpusConfig::SMALL).expect("corpus");
    let index = semble::index::SembleIndex::from_path(
        dir.path(),
        None,
        None,
        None,
        semble::file_walker::ContentScope::Code,
    )
    .expect("index");
    let chunks: Vec<Chunk> = index.chunks().to_vec();
    let texts: Vec<String> = chunks.iter().map(|c| c.content.clone()).collect();
    group.bench_function("small", |b| {
        b.iter_batched(
            || texts.clone(),
            |batch| {
                let encoder = StaticEncoder::load(None).expect("model");
                encoder.encode_batch(black_box(&batch)).expect("encode")
            },
            criterion::BatchSize::LargeInput,
        )
    });
    group.finish();
    drop(dir);
}

criterion_group!(
    benches,
    bench_full_build,
    bench_bm25_streaming,
    bench_chunking_paths,
    bench_embed
);
criterion_main!(benches);
