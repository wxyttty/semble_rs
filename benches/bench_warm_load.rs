//! Warm-load benchmarks: the agent-session hot path.
//!
//! Covers the three persisted artifacts (bincode payload, BM25 CSR sidecar,
//! pre-normalized embedding sidecar) plus the incremental-refresh patcher.
//! These paths were built specifically to cut warm start (parallel sidecar
//! reads, mmap, content-hash dirty absorption) - this suite is their
//! regression gate.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};
use tempfile::TempDir;

mod common;

use common::{create_mock_corpus, CorpusConfig};

/// Full warm load: `from_path` on an already-built cache. This is what an
/// agent pays per new process (CLI invocation, MCP restart).
fn bench_warm_hit(c: &mut Criterion) {
    let mut group = c.benchmark_group("warm/load");
    let dir = create_mock_corpus(CorpusConfig::MEDIUM).expect("corpus");
    // Seed the cache once (cold, outside timing).
    semble::index::SembleIndex::from_path(
        dir.path(),
        None,
        None,
        None,
        semble::file_walker::ContentScope::Code,
    )
    .expect("seed build");
    group.bench_function("medium_cache_hit", |b| {
        b.iter(|| {
            let index = semble::index::SembleIndex::from_path(
                black_box(dir.path()),
                None,
                None,
                None,
                semble::file_walker::ContentScope::Code,
            )
            .expect("warm load");
            black_box(index.chunks().len())
        })
    });
    group.finish();
    drop(dir);
}

/// Incremental refresh after touching a fraction of files. Measures the
/// content-hash dirty check + per-file re-encode at three change ratios;
/// the 1-file case must stay far below the full-build time.
fn bench_incremental_refresh(c: &mut Criterion) {
    let mut group = c.benchmark_group("warm/incremental_refresh");
    for touched in [1usize, 10, 100] {
        // Fresh corpus per ratio so stamp state is deterministic.
        let dir: TempDir = create_mock_corpus(CorpusConfig::SMALL).expect("corpus");
        semble::index::SembleIndex::from_path(
            dir.path(),
            None,
            None,
            None,
            semble::file_walker::ContentScope::Code,
        )
        .expect("seed build");
        // Touch N source files (content rewrite, so the content-hash verify
        // keeps them dirty - this measures the real refresh, not absorption).
        let mut touched_count = 0;
        for entry in walk_files(dir.path()) {
            if touched_count >= touched {
                break;
            }
            let original = std::fs::read_to_string(&entry).expect("read");
            std::fs::write(&entry, format!("{original}\n// bench touch {touched_count}")).expect("write");
            touched_count += 1;
        }
        let label = format!("touch_{touched}");
        group.bench_function(label, |b| {
            b.iter(|| {
                let mut index = semble::index::SembleIndex::from_path(
                    black_box(dir.path()),
                    None,
                    None,
                    None,
                    semble::file_walker::ContentScope::Code,
                )
                .expect("reload");
                black_box(index.refresh_incremental().expect("refresh"))
            })
        });
    }
    group.finish();
}

/// Touch-only noise absorption: rewrite the SAME bytes so the content-hash
/// verify downgrades everything to clean. This is the checkout/rsync
/// scenario - the bench should stay flat regardless of corpus size.
fn bench_touch_noise_absorption(c: &mut Criterion) {
    let mut group = c.benchmark_group("warm/touch_noise");
    let dir = create_mock_corpus(CorpusConfig::MEDIUM).expect("corpus");
    semble::index::SembleIndex::from_path(
        dir.path(),
        None,
        None,
        None,
        semble::file_walker::ContentScope::Code,
    )
    .expect("seed build");
    // Rewrite identical bytes (mtime-only change).
    for entry in walk_files(dir.path()) {
        let original = std::fs::read_to_string(&entry).expect("read");
        std::fs::write(&entry, original).expect("write same bytes");
    }
    group.bench_function("medium_all_touch", |b| {
        b.iter(|| {
            let index = semble::index::SembleIndex::from_path(
                black_box(dir.path()),
                None,
                None,
                None,
                semble::file_walker::ContentScope::Code,
            )
            .expect("reload");
            black_box(index.chunks().len())
        })
    });
    group.finish();
    drop(dir);
}

/// Depth-first file listing for touch loops. The walker lives behind
/// SembleIndex, but bench setup only needs paths - a tiny local walk keeps
/// the bench self-contained without exposing more crate internals.
fn walk_files(root: &Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if matches!(
                p.extension().and_then(|e| e.to_str()),
                Some("rs") | Some("py")
            ) {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

use std::path::Path;

criterion_group!(benches, bench_warm_hit, bench_incremental_refresh, bench_touch_noise_absorption);
criterion_main!(benches);
