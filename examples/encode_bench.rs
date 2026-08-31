//! Encode-path microbenchmark: measures end-to-end static-embedding throughput
//! on representative code-chunk-sized texts.
//!
//! Usage: cargo run --release --example encode_bench [num_texts]
//! honours TOKENIZERS_PARALLELISM so the nested-parallelism cost can be
//! measured directly:
//!   TOKENIZERS_PARALLELISM=off cargo run --release --example encode_bench
use std::time::Instant;

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(20000);

    // Representative code-chunk texts: slice real source files into
    // chunk-sized windows (semble chunks are <= ~750 chars).
    let mut texts: Vec<String> = Vec::with_capacity(n);
    let src_files: Vec<_> = std::fs::read_dir("src")
        .expect("run from repo root")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "rs"))
        .collect();
    let contents: Vec<String> = src_files
        .iter()
        .filter_map(|p| std::fs::read_to_string(p).ok())
        .collect();
    let mut seed: u64 = 0x12345678;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    while texts.len() < n {
        let content = &contents[(next() as usize) % contents.len()];
        let start = (next() as usize) % content.len().saturating_sub(700).max(1);
        let len = 300 + (next() as usize) % 450;
        let end = (start + len).min(content.len());
        // Snap to char boundaries (source contains box-drawing UTF-8).
        let mut start = start;
        while start < end && !content.is_char_boundary(start) {
            start += 1;
        }
        let mut end = end;
        while end < content.len() && !content.is_char_boundary(end) {
            end += 1;
        }
        let mut text = content[start..end].to_string();
        while text.len() < 300 {
            text.push_str(" fn example_inline() { let value = compute(value); }\n");
        }
        texts.push(text);
    }

    let encoder = semble::encoder::StaticEncoder::load(None).expect("model load");
    let chars: usize = texts.iter().map(|t| t.len()).sum();
    println!(
        "texts={} avg_chars={} threads={}",
        texts.len(),
        chars / texts.len(),
        rayon_current()
    );

    // Warm-up (tokenizer setup, page cache).
    let _ = encoder.encode_batch(&texts[..texts.len().min(512)]);

    for round in 0..2 {
        let started = Instant::now();
        let matrix = encoder.encode_batch(&texts).expect("encode");
        let elapsed = started.elapsed();
        let us_per_text = elapsed.as_micros() as f64 / texts.len() as f64;
        println!(
            "round{}: {:?} total, {:.1} us/text, {:.0} texts/s, matrix {}x{}",
            round,
            elapsed,
            us_per_text,
            texts.len() as f64 / elapsed.as_secs_f64(),
            matrix.nrows(),
            matrix.ncols(),
        );
    }
}

fn rayon_current() -> usize {
    rayon::current_num_threads()
}
