use anyhow::{Context, Result};
use model2vec_rs::model::StaticModel;
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rayon::prelude::*;

const DEFAULT_MODEL_NAME: &str = "minishlab/potion-code-16M-v2";

pub struct StaticEncoder {
    model: StaticModel,
    dim: usize,
    model_id: String,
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
        })
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn embedding_dim(&self) -> usize {
        self.dim
    }

    pub fn encode_single(&self, text: &str) -> Result<Array1<f32>> {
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
            let similarities = embeddings.dot(&query_norm);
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
