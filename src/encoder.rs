use anyhow::{Context, Result};
use model2vec_rs::model::StaticModel;
use ndarray::{Array1, Array2, Axis};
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
        // model2vec-rs <=0.2.1 encodes single-threaded; tokenize + pool are
        // read-only on the shared model, so fan out across rayon workers.
        // Slices keep result order deterministic.
        let threads = rayon::current_num_threads().max(1);
        let slice_len = (texts.len() / threads).clamp(512, 8192);
        let batches: Vec<Vec<Vec<f32>>> = texts
            .par_chunks(slice_len)
            .map(|slice| self.model.encode(slice))
            .collect();
        let n: usize = batches.iter().map(|b| b.len()).sum();
        let flat: Vec<f32> = batches
            .into_iter()
            .flat_map(|b| b.into_iter().flatten())
            .collect();
        Array2::from_shape_vec((n, self.dim), flat).context("Failed to reshape embeddings")
    }
}

pub struct SemanticIndex {
    embeddings: Array2<f32>,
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
        Self { embeddings }
    }

    /// Warm-load constructor for sidecars that already store unit-norm rows:
    /// skips the normalize pass (126ms on a 222k-row repo).
    pub fn from_flat_normalized(values: Vec<f32>, dim: usize) -> anyhow::Result<Self> {
        if dim == 0 {
            return Ok(Self {
                embeddings: Array2::zeros((0, 0)),
            });
        }
        if values.len() % dim != 0 {
            anyhow::bail!("flat embeddings are not divisible by dimension");
        }
        let embeddings = Array2::from_shape_vec((values.len() / dim, dim), values)
            .context("failed to reshape flat embeddings")?;
        Ok(Self { embeddings })
    }

    pub fn to_rows(&self) -> Vec<Vec<f32>> {
        self.embeddings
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
        self.embeddings.view()
    }

    pub fn from_flat(values: Vec<f32>, dim: usize) -> anyhow::Result<Self> {
        if dim == 0 {
            return Ok(Self {
                embeddings: Array2::zeros((0, 0)),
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

        if let Some(selector) = selector {
            let mut dists: Vec<(usize, f32)> = selector
                .iter()
                .filter(|&&idx| idx < self.embeddings.nrows())
                .map(|&idx| {
                    let sim: f32 = self.embeddings.row(idx).dot(&query_norm);
                    (idx, 1.0 - sim)
                })
                .collect();
            dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            dists.truncate(k);
            dists
        } else {
            let similarities = self.embeddings.dot(&query_norm);
            let mut dists: Vec<(usize, f32)> = similarities
                .iter()
                .enumerate()
                .map(|(idx, &sim)| (idx, 1.0 - sim))
                .collect();
            if k < dists.len() {
                dists.select_nth_unstable_by(k, |a, b| {
                    a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                });
                dists.truncate(k);
            }
            dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            dists
        }
    }
}
