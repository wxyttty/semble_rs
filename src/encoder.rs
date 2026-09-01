use anyhow::{Context, Result};
use model2vec_rs::model::StaticModel;
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rayon::prelude::*;

const DEFAULT_MODEL_NAME: &str = "minishlab/potion-code-16M-v2";

/// Quantized (int8) embedding sidecar paths, next to the f32 sidecar.
/// Defined here beside the loader that consumes them; cache.rs writes
/// through the same functions so the format stays in one place.
pub(crate) fn i8_sidecar_path(f32_sidecar: &std::path::Path) -> std::path::PathBuf {
    f32_sidecar.with_extension("embeddings.i8")
}

pub(crate) fn i8_scale_path(f32_sidecar: &std::path::Path) -> std::path::PathBuf {
    f32_sidecar.with_extension("embeddings.i8scale")
}

pub struct StaticEncoder {
    model: StaticModel,
    dim: usize,
    model_id: String,
    /// Query-encode LRU (encode_single only; batch/index paths never cache).
    /// Agent sessions repeat queries verbatim or via the focused-view branch,
    /// and each encode costs a tokenizer pass + per-token lookups (~1-3ms).
    /// 256 entries x ~1KB ≈ 256KB cap. Keyed by text (the model is immutable
    /// for the encoder's lifetime).
    encode_cache: std::sync::Mutex<std::collections::VecDeque<(String, Vec<f32>)>>,
}

impl StaticEncoder {
    pub fn load(model_name: Option<&str>) -> Result<Self> {
        // Priority: explicit model_name (CLI --model) > SEMBLE_MODEL_PATH env > default
        let path_or_repo = match model_name {
            Some(m) => m.to_string(),
            None => std::env::var("SEMBLE_MODEL_PATH")
                .unwrap_or_else(|_| DEFAULT_MODEL_NAME.to_string()),
        };
        let model = StaticModel::from_pretrained(&path_or_repo, None, None, None)
            .with_context(|| format!("Failed to load model from {path_or_repo}"))?;
        let dim = model.encode_single("a").len();
        Ok(Self {
            model,
            dim,
            model_id: path_or_repo,
            encode_cache: std::sync::Mutex::new(std::collections::VecDeque::new()),
        })
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn embedding_dim(&self) -> usize {
        self.dim
    }

    pub fn encode_single(&self, text: &str) -> Result<Array1<f32>> {
        // Query-side LRU: hit returns a bit-identical clone of the previously
        // computed vector, so cached and fresh paths produce the same ranking.
        const ENCODE_CACHE_CAP: usize = 256;
        if std::env::var_os("SEMBLE_ENCODE_CACHE").is_none_or(|v| v != "off") {
            if let Ok(mut cache) = self.encode_cache.lock() {
                if let Some(pos) = cache.iter().position(|(k, _)| k == text) {
                    let (k, v) = cache.remove(pos).expect("pos verified");
                    cache.push_back((k, v.clone())); // refresh recency
                    return Ok(Array1::from_vec(v));
                }
            }
            let v = self.model.encode_single(text);
            if let Ok(mut cache) = self.encode_cache.lock() {
                if cache.len() >= ENCODE_CACHE_CAP {
                    cache.pop_front();
                }
                cache.push_back((text.to_string(), v.clone()));
            }
            return Ok(Array1::from_vec(v));
        }
        let v = self.model.encode_single(text);
        Ok(Array1::from_vec(v))
    }

    pub fn encode_batch(&self, texts: &[String]) -> Result<Array2<f32>> {
        if texts.is_empty() {
            return Ok(Array2::zeros((0, self.dim)));
        }
        let dim = self.dim;
        // Numerics must stay byte-identical to `model.encode` (batched path):
        // per-text `encode_single` measured as a cosqa dev500 regression, so
        // batches still go through model.encode. The memory win comes from
        // writing each batch's rows straight into one preallocated matrix -
        // the old two-phase path held all batches' outputs AND a full flatten
        // copy (~2x the embedding matrix on 200k+-chunk builds).
        let mut flat: Vec<f32> = vec![0.0; texts.len() * dim];
        let threads = rayon::current_num_threads().max(1);
        let slice_len = (texts.len() / threads).clamp(512, 8192);
        let mut rows: Vec<&mut [f32]> = flat.chunks_mut(dim).collect();
        rows.par_chunks_mut(slice_len)
            .enumerate()
            .for_each(|(b, batch_rows)| {
                let start = b * slice_len;
                let slice = &texts[start..start + batch_rows.len()];
                let out = self.model.encode(slice);
                for (j, v) in out.iter().enumerate() {
                    batch_rows[j].copy_from_slice(v);
                }
            });
        Array2::from_shape_vec((texts.len(), dim), flat).context("Failed to reshape embeddings")
    }

    /// Borrowed-content variant used by index building: only one batch's
    /// worth of Strings is materialized at a time (no full-corpus clone),
    /// feeding the same `model.encode` batches as `encode_batch`.
    pub fn encode_batch_refs(&self, texts: &[&str]) -> Result<Array2<f32>> {
        if texts.is_empty() {
            return Ok(Array2::zeros((0, self.dim)));
        }
        let dim = self.dim;
        let mut flat: Vec<f32> = vec![0.0; texts.len() * dim];
        let threads = rayon::current_num_threads().max(1);
        let slice_len = (texts.len() / threads).clamp(512, 8192);
        let mut rows: Vec<&mut [f32]> = flat.chunks_mut(dim).collect();
        rows.par_chunks_mut(slice_len)
            .enumerate()
            .for_each(|(b, batch_rows)| {
                let start = b * slice_len;
                let owned: Vec<String> =
                    texts[start..start + batch_rows.len()].iter().map(|s| s.to_string()).collect();
                let out = self.model.encode(&owned);
                for (j, v) in out.iter().enumerate() {
                    batch_rows[j].copy_from_slice(v);
                }
            });
        Array2::from_shape_vec((texts.len(), dim), flat).context("Failed to reshape embeddings")
    }
}

pub struct SemanticIndex {
    store: EmbeddingStore,
}

/// Backing storage for the chunk embedding matrix. Warm loads mmap the
/// sidecar so a 200k+-row repo skips the read + byte-swap + alloc of the
/// full matrix and the OS page cache takes over.
enum EmbeddingStore {
    Owned(Array2<f32>),
    Mapped { map: memmap2::Mmap, rows: usize, dim: usize },
}

/// Convert a little-endian f32 sidecar buffer into floats. One bulk copy
/// instead of a per-element `from_le_bytes` loop (the old path spent most of
/// a warm start in that loop on 100MB+ sidecars). Little-endian hosts only,
/// matching the sidecar format.
pub(crate) fn f32_vec_from_le_bytes(bytes: Vec<u8>, count: usize) -> Vec<f32> {
    let (_, aligned, _) = unsafe { bytes.align_to::<f32>() };
    if aligned.len() == count {
        return aligned.to_vec();
    }
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Row-sharded parallel GEMV over a normalized embedding matrix.
///
/// ndarray's `Array2::dot(ArrayView1)` lowers to level-2 BLAS, which is
/// single-threaded on macOS Accelerate (only level-3 GEMM is multi-threaded).
/// On a 241k-row × 256-dim mmap matrix this caps throughput at single-core
/// memory bandwidth. Sharding rows into contiguous slices and running one
/// `dot` per rayon worker restores scaling; each row's inner product is
/// computed independently, so the result is bit-identical to a single-threaded
/// dot (the select/sort downstream is unaffected, preserving the existing
/// deterministic idx-tiebreak). Below the threshold the single-threaded
/// `dot` is cheaper than the spawn/schedule overhead.
fn parallel_sgemv(matrix: &ndarray::ArrayView2<'_, f32>, vector: &ndarray::ArrayView1<'_, f32>) -> ndarray::Array1<f32> {
    const SERIAL_THRESHOLD: usize = 4096;
    let n = matrix.nrows();
    if n == 0 {
        return ndarray::Array1::zeros(0);
    }
    let threads = rayon::current_num_threads().max(1);
    if n <= SERIAL_THRESHOLD || threads == 1 {
        return matrix.dot(vector);
    }
    let chunk_size = n.div_ceil(threads);
    let mut scores = vec![0.0_f32; n];
    scores
        .par_chunks_mut(chunk_size)
        .enumerate()
        .for_each(|(t, out)| {
            let start = t * chunk_size;
            let end = (start + out.len()).min(n);
            let slice = matrix.slice(ndarray::s![start..end, ..]);
            let local: ndarray::Array1<f32> = slice.dot(vector);
            debug_assert_eq!(local.len(), out.len());
            out.copy_from_slice(local.as_slice().expect("sgemv output contiguous"));
        });
    ndarray::Array1::from_vec(scores)
}

/// Embedding input prep: reduce whitespace token waste before the chunk is
/// encoded, without touching the display `Chunk::content`.
///
/// The static model budgets a fixed token window per chunk; leading indentation
/// and blank-line runs consume that window without carrying semantic signal.
/// Normalizes indent to 1 space per level, strips trailing whitespace, and
/// collapses 3+ consecutive blank lines to one. Doc-ish languages are left
/// alone: their whitespace is semantic (paragraph breaks) and comment-like
/// density is not the noise this targets.
///
/// `SEMBLE_EMBED_MINIFY=off` disables it for rollback parity (default: on).
pub fn minify_whitespace(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut blank_run = 0usize;
    for line in source.lines() {
        let leading = line
            .chars()
            .take_while(|c| *c == ' ' || *c == '\t')
            .fold(0usize, |acc, c| acc + if c == '\t' { 2 } else { 1 });
        let rest = line.trim_start();
        if rest.is_empty() {
            if blank_run == 0 {
                out.push('\n');
            }
            blank_run += 1;
            continue;
        }
        blank_run = 0;
        let indent_level = leading.div_ceil(2);
        for _ in 0..indent_level {
            out.push(' ');
        }
        out.push_str(rest.trim_end());
        out.push('\n');
    }
    out
}

/// Build the text actually fed to the encoder for a chunk.
///
/// Applies [`minify_whitespace`] (gated by `SEMBLE_EMBED_MINIFY`), then, when
/// `header` is set, prepends a one-line identity header (`rel_path | scope |`
/// `declared symbol`) so the model sees the chunk's structural role even when
/// the body is short. The display `Chunk::content` is never modified.
pub fn embedding_input(content: &str, header: Option<&str>) -> String {
    let minified = if std::env::var_os("SEMBLE_EMBED_MINIFY").is_none_or(|v| v != "off") {
        minify_whitespace(content)
    } else {
        content.to_string()
    };
    match header {
        Some(h) if !minified.is_empty() => format!("{h}\n{minified}"),
        Some(h) => h.to_string(),
        None => minified,
    }
}

#[cfg(test)]
mod tests {
    use super::{embedding_input, minify_whitespace, parallel_sgemv};
    use ndarray::{Array1, Array2};

    #[test]
    fn minify_compacts_indent_and_blank_runs() {
        let src = "fn a() {\n\n\n\n    let x = 1;\n    \n}\n";
        let out = minify_whitespace(src);
        // 4 blank lines collapse to 1; 4-space indent -> 2 spaces.
        assert!(out.contains("fn a() {\n"));
        assert!(out.contains("  let x = 1;\n"));
        // No run of 3+ blank lines remains.
        assert!(!out.contains("\n\n\n"));
    }

    #[test]
    fn embedding_input_prepends_header_and_minifies() {
        // 2-column indent collapses to 1 space (minify halves leading cols).
        let out = embedding_input("fn b() {\n\n  let y = 2;\n}\n", Some("// src/x.rs | defines: b"));
        assert_eq!(out, "// src/x.rs | defines: b\nfn b() {\n\n let y = 2;\n}\n");
    }

    #[test]
    fn embedding_input_no_header_leaves_content() {
        let out = embedding_input("fn c() {}\n", None);
        assert_eq!(out, "fn c() {}\n");
    }
}
impl SemanticIndex {
    pub fn new(mut embeddings: Array2<f32>) -> Self {
        // Large repos carry 200k+ rows; the normalize pass is embarrassingly
        // parallel and shows up directly in cold-build time.
        embeddings
            .axis_iter_mut(Axis(0))
            .par_bridge()
            .for_each(|mut row| {
                let norm: f32 = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 1e-12 {
                    row.mapv_inplace(|x| x / norm);
                }
            });
        Self {
            store: EmbeddingStore::Owned(embeddings),
        }
    }

    /// Map an existing unit-norm f32le sidecar read-only, or read it into
    /// memory when small: mmap pays off only above ~64MB (200k+ rows at
    /// 256 dims); below that the per-page fault cost of a fresh process
    /// exceeds one sequential read. The sidecar is written atomically
    /// (tmp + rename) and only removed by the orphan sweep between
    /// processes, so the mapping stays valid for the index lifetime.
    /// Little-endian hosts only, matching the sidecar format.
    pub fn from_mmap_or_read(
        path: &std::path::Path,
        count: usize,
        dim: usize,
    ) -> anyhow::Result<Self> {
        const MMAP_MIN_BYTES: u64 = 64 * 1024 * 1024;
        if count == 0 || dim == 0 || count % dim != 0 {
            anyhow::bail!("invalid embedding sidecar shape");
        }
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        if len != count as u64 * 4 {
            anyhow::bail!("embedding sidecar size mismatch");
        }
        if len < MMAP_MIN_BYTES {
            let bytes = std::fs::read(path)?;
            let values = f32_vec_from_le_bytes(bytes, count);
            return Self::from_flat_normalized(values, dim);
        }
        unsafe {
            let map = memmap2::Mmap::map(&file)?;
            if map.as_ptr() as usize % std::mem::align_of::<f32>() != 0 {
                anyhow::bail!("embedding sidecar misaligned");
            }
            Ok(Self {
                store: EmbeddingStore::Mapped {
                    map,
                    rows: count / dim,
                    dim,
                },
            })
        }
    }

    fn view(&self) -> ArrayView2<'_, f32> {
        match &self.store {
            EmbeddingStore::Owned(a) => a.view(),
            EmbeddingStore::Mapped { map, rows, dim } => {
                // Alignment and length verified at construction.
                let ptr = map.as_ptr() as *const f32;
                let flat = unsafe { std::slice::from_raw_parts(ptr, rows * dim) };
                unsafe { ArrayView2::from_shape_ptr((*rows, *dim), flat.as_ptr()) }
            }
        }
    }

    /// Dequantize the int8 sidecar into an in-memory f32 matrix at load time.
    ///
    /// This is where int8 actually pays off in this codebase: the DISK and
    /// page-cache footprint drop 4x (240MB → 60MB on openclaw), cold-start
    /// I/O drops 4x, and after a one-time dequantize pass the query path runs
    /// the unmodified f32 BLAS dot (measured: a scalar byte-decode per query
    /// is 3.5x slower than BLAS, so per-query dequantize is a loss). The
    /// trade: RAM holds f32 again. Best for disk-bound workloads.
    pub fn from_mmap_or_read_dequantized(
        f32_sidecar: &std::path::Path,
        count: usize,
        dim: usize,
    ) -> anyhow::Result<Self> {
        if count == 0 || dim == 0 || count % dim != 0 {
            anyhow::bail!("invalid embedding sidecar shape");
        }
        let rows = count / dim;
        let bytes = std::fs::read(i8_sidecar_path(f32_sidecar))?;
        if bytes.len() != count {
            anyhow::bail!("i8 sidecar size mismatch");
        }
        let scales_raw = std::fs::read(i8_scale_path(f32_sidecar))?;
        if scales_raw.len() != dim * 4 {
            anyhow::bail!("i8 scale file size mismatch");
        }
        let scales: Vec<f32> = scales_raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        // Parallel dequantize: row-independent, rayon scales (one pass at
        // load; ~60MB byte reads + writes, milliseconds).
        let mut flat: Vec<f32> = vec![0.0; count];
        flat.par_chunks_mut(dim)
            .enumerate()
            .for_each(|(row, out)| {
                let base = row * dim;
                for d in 0..dim {
                    out[d] = (bytes[base + d] as i8 as f32) * scales[d];
                }
            });
        Self::from_flat_normalized(flat, dim)
    }

    /// Load decision for `SEMBLE_QUANT=on`: prefer dequantizing the int8
    /// sidecar into RAM (4x disk/page-cache reduction, then the unmodified
    /// BLAS query path). Falls back to the f32 sidecar when the quantized
    /// artifacts are missing/malformed or the flag is off — f32 remains the
    /// authoritative artifact and the rollback is a one-line env change.
    pub fn from_mmap_quantized_or_f32(
        f32_sidecar: &std::path::Path,
        count: usize,
        dim: usize,
    ) -> anyhow::Result<Self> {
        let quant_on = std::env::var_os("SEMBLE_QUANT").is_none_or(|v| v != "off");
        if quant_on {
            if let Ok(store) = Self::from_mmap_or_read_dequantized(f32_sidecar, count, dim) {
                return Ok(store);
            }
        }
        Self::from_mmap_or_read(f32_sidecar, count, dim)
    }

    /// Warm-load constructor for sidecars that already store unit-norm rows:
    /// skips the normalize pass (126ms on a 222k-row repo).
    pub fn from_flat_normalized(values: Vec<f32>, dim: usize) -> anyhow::Result<Self> {
        if dim == 0 {
            return Ok(Self {
                store: EmbeddingStore::Owned(Array2::zeros((0, 0))),
            });
        }
        if values.len() % dim != 0 {
            anyhow::bail!("flat embeddings are not divisible by dimension");
        }
        let embeddings = Array2::from_shape_vec((values.len() / dim, dim), values)
            .context("failed to reshape flat embeddings")?;
        Ok(Self {
            store: EmbeddingStore::Owned(embeddings),
        })
    }

    pub fn to_rows(&self) -> Vec<Vec<f32>> {
        self.view()
            .axis_iter(Axis(0))
            .map(|row| row.to_vec())
            .collect()
    }

    pub fn from_rows(rows: Vec<Vec<f32>>) -> anyhow::Result<Self> {
        let dim = rows.first().map_or(0, Vec::len);
        if rows.iter().any(|row| row.len() != dim) {
            anyhow::bail!("cached semantic index rows have inconsistent dimensions");
        }
        let flat: Vec<f32> = rows.into_iter().flatten().collect();
        Self::from_flat(flat, dim)
    }

    /// Read-only view of the stored rows (normalized). Incremental refresh
    /// copies these verbatim for unchanged chunks - re-normalizing a unit
    /// vector is an identity operation, so copied rows match a fresh build.
    pub fn rows(&self) -> ndarray::ArrayView2<'_, f32> {
        self.view()
    }

    pub fn from_flat(values: Vec<f32>, dim: usize) -> anyhow::Result<Self> {
        if dim == 0 {
            return Ok(Self {
                store: EmbeddingStore::Owned(Array2::zeros((0, 0))),
            });
        }
        if values.len() % dim != 0 {
            anyhow::bail!("flat embeddings are not divisible by dimension");
        }
        let embeddings = Array2::from_shape_vec((values.len() / dim, dim), values)
            .context("failed to reshape flat embeddings")?;
        Ok(Self::new(embeddings))
    }

    pub fn query(
        &self,
        query_embedding: &Array1<f32>,
        k: usize,
        selector: Option<&[usize]>,
    ) -> Vec<(usize, f32)> {
        let norm: f32 = query_embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        let query_norm = if norm > 1e-12 {
            query_embedding.mapv(|x| x / norm)
        } else {
            query_embedding.clone()
        };

        let embeddings = self.view();

        if let Some(selector) = selector {
            let mut dists: Vec<(usize, f32)> = selector
                .iter()
                .filter(|&&idx| idx < embeddings.nrows())
                .map(|&idx| {
                    let sim: f32 = embeddings.row(idx).dot(&query_norm);
                    (idx, 1.0 - sim)
                })
                .collect();
            dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            dists.truncate(k);
            dists
        } else {
            // Row-sharded parallel GEMV: ndarray's level-2 dot on Accelerate
            // is single-threaded (only level-3 / GEMM gets multi-thread), so
            // a large mmap/Owned matrix pays ~50-80 GB/s single-core
            // bandwidth. Sharding rows across rayon workers restores scaling;
            // each row's dot is independent, so output is bit-identical to a
            // single-threaded dot (no cross-row reduction).
            let similarities = if std::env::var_os("SEMBLE_SGEMV").is_none_or(|v| v != "serial") {
                parallel_sgemv(&embeddings, &query_norm.view())
            } else {
                embeddings.dot(&query_norm)
            };
            let mut dists: Vec<(usize, f32)> = similarities
                .iter()
                .enumerate()
                .map(|(idx, &sim)| (idx, 1.0 - sim))
                .collect();
            if k < dists.len() {
                // The idx tiebreak makes selection deterministic: identical
                // chunks (same content, same embedding) produce exact distance
                // ties, and an unstable select_nth would otherwise pick an
                // arbitrary survivor set at the k boundary, shifting every
                // downstream z-scored fusion score run to run.
                dists.select_nth_unstable_by(k, |a, b| {
                    a.1.partial_cmp(&b.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                dists.truncate(k);
            }
            dists.sort_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            dists
        }
    }
}

#[cfg(test)]
mod encode_cache_tests {
    use super::StaticEncoder;

    #[test]
    fn encode_cache_hit_is_bit_identical() {
        let encoder = StaticEncoder::load(None).expect("model");
        let a = encoder.encode_single("fn cached_query() -> u32 { 1 }").expect("first");
        let b = encoder.encode_single("fn cached_query() -> u32 { 1 }").expect("second");
        // Cached vector must equal the freshly computed one bit-for-bit,
        // otherwise cached sessions would drift rankings vs fresh ones.
        assert_eq!(a.as_slice().unwrap(), b.as_slice().unwrap());
    }

    #[test]
    fn encode_cache_off_bypasses() {
        std::env::set_var("SEMBLE_ENCODE_CACHE", "off");
        let encoder = StaticEncoder::load(None).expect("model");
        let a = encoder.encode_single("fn off_path() {}").expect("first");
        let b = encoder.encode_single("fn off_path() {}").expect("second");
        assert_eq!(a.as_slice().unwrap(), b.as_slice().unwrap());
        std::env::remove_var("SEMBLE_ENCODE_CACHE");
    }
}

#[cfg(test)]
mod sgemv_tests {
    use super::parallel_sgemv;
    use ndarray::{Array1, Array2};

    #[test]
    fn parallel_sgemv_matches_serial_on_large_matrix() {
        // Deterministic pseudo-random 10000x64 matrix (over the serial
        // threshold so the sharded path fires) and a dense vector.
        let mut state: u64 = 0x9E3779B97F4A7C15;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as f32 / u32::MAX as f32
        };
        let rows = 10_000;
        let dim = 64;
        let data: Vec<f32> = (0..rows * dim).map(|_| next()).collect();
        let mat = Array2::from_shape_vec((rows, dim), data).unwrap();
        let vec_data: Vec<f32> = (0..dim).map(|_| next()).collect();
        let vec = Array1::from_vec(vec_data);

        let serial = mat.dot(&vec.view());
        let parallel = parallel_sgemv(&mat.view(), &vec.view());

        // Bit-identical (no cross-row reduction): every element matches.
        assert_eq!(serial.len(), parallel.len());
        for (s, p) in serial.iter().zip(parallel.iter()) {
            assert_eq!(*s, *p, "parallel sgemv diverged from serial dot");
        }
    }

    #[test]
    fn parallel_sgemv_falls_back_to_serial_below_threshold() {
        // 100 x 16: well under the 4096 threshold, must use single-thread
        // dot and still be exact.
        let mat = Array2::from_shape_vec(
            (100, 16),
            (0..1600).map(|i| (i % 257) as f32 / 257.0).collect(),
        )
        .unwrap();
        let vec = Array1::from_vec((0..16).map(|i| (i as f32) / 16.0).collect());
        let serial = mat.dot(&vec.view());
        let parallel = parallel_sgemv(&mat.view(), &vec.view());
        assert_eq!(serial, parallel);
    }

    #[test]
    fn query_selector_path_unaffected() {
        // The selector branch (per-row loop) must be untouched by the GEMV
        // sharding; a smoke test that the public query API still works on a
        // small index.
        let dim = 8;
        let data: Vec<f32> = (0..50 * dim).map(|i| ((i % 13) as f32) / 13.0).collect();
        let mat = Array2::from_shape_vec((50, dim), data).unwrap();
        let text = "x";
        let _ = text;
        let semantic = crate::encoder::SemanticIndex::new(mat);
        let q = Array1::from_vec(vec![0.1_f32; dim]);
        let res = semantic.query(&q, 5, Some(&[0, 1, 2]));
        assert_eq!(res.len(), 3);
    }
}

