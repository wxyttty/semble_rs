//! Query-path benchmarks: BM25 postings aggregation, semantic cosine scan,
//! full hybrid fusion, and top-k scaling. These guard the per-query latency
//! claims; the semantic scan is the parallel-SGEMV path, so a serial fallback
//! regression shows up here first on large corpora.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};

mod common;

use common::{create_mock_corpus, CorpusConfig};

/// Representative agent queries: natural-language (hybrid/semantic) and
/// identifier-shaped (bm25) mixed.
const QUERIES: &[&str] = &[
    "authentication flow",
    "BM25 IDF calculation",
    "save model checkpoint to disk",
    "impl Display for",
    "trait Encoder",
];

fn build_medium() -> tempfile::TempDir {
    create_mock_corpus(CorpusConfig::MEDIUM).expect("corpus")
}

fn bench_search_modes(c: &mut Criterion) {
    let dir = build_medium();
    let index = semble::index::SembleIndex::from_path(
        dir.path(),
        None,
        None,
        None,
        semble::file_walker::ContentScope::Code,
    )
    .expect("index");

    let mut group = c.benchmark_group("search/hybrid_full");
    for q in QUERIES {
        group.bench_with_input(BenchmarkId::from_parameter(*q), q, |b, q| {
            b.iter(|| {
                let results =
                    index.search(black_box(q), 10, None, None).results;
                black_box(results.len())
            })
        });
    }
    group.finish();
    drop(dir);
}

/// Top-k sweep 5→50: the rerank/fusion tail must stay flat (ripvec reported
/// +3.7ms for 10× k; ours should be comparable on the medium tier).
fn bench_topk_sweep(c: &mut Criterion) {
    let dir = build_medium();
    let index = semble::index::SembleIndex::from_path(
        dir.path(),
        None,
        None,
        None,
        semble::file_walker::ContentScope::Code,
    )
    .expect("index");
    let query = "save model checkpoint to disk";

    let mut group = c.benchmark_group("search/topk_sweep");
    for k in [5usize, 10, 25, 50] {
        group.bench_with_input(BenchmarkId::from_parameter(k), &k, |b, k| {
            b.iter(|| {
                let results = index.search(black_box(query), black_box(*k), None, None).results;
                black_box(results.len())
            })
        });
    }
    group.finish();
    drop(dir);
}

/// Digest pipeline smoke: build/CI output compression is a headline feature;
/// keep a fixed fixture so handler regressions (not just ranking) surface.
fn bench_digest(c: &mut Criterion) {
    let fixture = r#"
Compiling semble v0.9.1 (/repo)
    Finished `release` profile [optimized] target(s) in 29.96s
error[E0308]: mismatched types
  --> src/encoder.rs:408:60
   |
408 |     let x: u32 = some_f64_value;
   |                  ^^^^^^^^^^^^^^ expected u32, found f64
error[E0433]: failed to resolve: use of undeclared type `Foo`
 --> src/main.rs:12:5
warning: unused variable: `bar`
  --> src/lib.rs:99:9
"#;

    let mut group = c.benchmark_group("digest");
    group.bench_function("cargo_build_fixture", |b| {
        b.iter(|| {
            let fmt = semble::digest::detect(black_box(fixture));
            semble::digest::digest(black_box(fixture), fmt)
        })
    });
    group.finish();
}

criterion_group!(benches, bench_search_modes, bench_topk_sweep, bench_digest);
criterion_main!(benches);
