//! Optional reranker layer: `lightonai/LateOn-Code-edge` via ONNX.
//!
//! A 16.8M-param ColBERT-style multi-vector model (ModernBERT backbone, 48-dim
//! per-token embeddings, Apache-2.0) run in-process on CPU. Measured on the
//! CosQA dev500 experiments: +8.1pt NDCG@10 over the first stage at ~110ms per
//! query - the same order of magnitude class the product decision set as the
//! ceiling (rerankers two orders slower than the static embedder were rejected;
//! this one fits inside two).
//!
//! Policy (measured, docs/SWE_EXPLORE_HANDOFF.md part 37b/47):
//! - English/code queries rerank; CJK queries do NOT (the model has no CJK
//!   training and measured -10/-10 on Chinese benchmarks), the CJK gate is
//!   `contains_cjk`.
//! - Failures never break search: any load/inference error falls back to the
//!   first-stage ordering.
//!
//! Scoring replicates PyLate: query sequence `[bos, [Q], tokens..., eos]`
//! (prefix inserted at position 1, truncation budget `query_length - 1`),
//! documents `[bos, [D], tokens..., eos]` capped at `document_length - 1`.
//! Punctuation skiplist applies to document tokens at scoring time only; all
//! kept token vectors are L2-normalized; MaxSim = sum over query tokens of the
//! max dot product against document tokens.

#[cfg(feature = "rerank")]
use anyhow::{Context, Result};
#[cfg(feature = "rerank")]
use std::collections::HashSet;
#[cfg(feature = "rerank")]
use std::path::PathBuf;
#[cfg(not(feature = "rerank"))]
use anyhow::Result;
use std::sync::OnceLock;

pub const DEFAULT_MODEL_REPO: &str = "lightonai/LateOn-Code-edge";
/// Candidates reranked per query (the pool size used by the CosQA experiments).
pub const RERANK_POOL: usize = 30;
/// Token ids for punctuation are skipped on the document side at scoring time
/// (PyLate skiplist_words; encoding still sees them).
const SKIPLIST_WORDS: [&str; 32] = [
    "!", "\"", "#", "$", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".", "/",
    ":", ";", "<", "=", ">", "?", "@", "[", "\\", "]", "^", "_", "`", "{", "|",
    "}", "~",
];

#[derive(Debug, Clone, serde::Serialize)]
pub struct RerankInfo {
    pub model: String,
    pub pool: usize,
    pub elapsed_ms: u128,
}

/// True when the query should skip reranking under the measured policy: any
/// CJK (Han / Hangul / Kana) character means the model has no signal.
pub fn contains_cjk(query: &str) -> bool {
    query.chars().any(|c| {
        matches!(c as u32,
            0x4E00..=0x9FFF   // CJK Unified Ideographs
            | 0x3400..=0x4DBF // Extension A
            | 0xF900..=0xFAFF // Compatibility Ideographs
            | 0xAC00..=0xD7A3 // Hangul Syllables
            | 0x1100..=0x11FF // Hangul Jamo
            | 0x3040..=0x30FF // Kana
        )
    })
}

#[cfg(feature = "rerank")]
struct LateOnReranker {
    /// ort's run() needs &mut; the reranker is shared as a &'static so the
    /// session lives behind a mutex (one rerank at a time, which matches the
    /// single-threaded tool loop).
    session: std::sync::Mutex<ort::session::Session>,
    tokenizer: tokenizers::Tokenizer,
    /// 1_Dense weight [512, 256] applied in-process when the ONNX graph covers
    /// only the transformer; None when the graph already projects to 48 dims.
    dense1: Option<Vec<f32>>,
    dense2: Option<Vec<f32>>,
    query_prefix_id: u32,
    document_prefix_id: u32,
    bos_id: u32,
    eos_id: u32,
    skiplist: HashSet<u32>,
    query_length: usize,
    document_length: usize,
    embed_dim: usize,
    model_name: String,
}

#[cfg(feature = "rerank")]
static RERANKER: OnceLock<Result<LateOnReranker, String>> = OnceLock::new();

/// Resolve the model directory: `SEMBLE_RERANK_MODEL` local path override, or
/// the semble cache with the HF files downloaded on first use.
#[cfg(feature = "rerank")]
fn model_dir() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("SEMBLE_RERANK_MODEL") {
        let path = PathBuf::from(path);
        anyhow::ensure!(
            path.join("model_int8.onnx").exists() || path.join("model.onnx").exists(),
            "SEMBLE_RERANK_MODEL={path:?} does not contain model_int8.onnx or model.onnx"
        );
        return Ok(path);
    }
    let dir = dirs::cache_dir()
        .context("no cache directory available")?
        .join("semble/rerank/LateOn-Code-edge");
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[cfg(feature = "rerank")]
fn fetch_to(url: &str, dest: &PathBuf) -> Result<()> {
    let tmp = dest.with_extension("tmp");
    {
        let response = ureq::get(url).call().context(format!("GET {url}"))?;
        let mut file = std::fs::File::create(&tmp)?;
        std::io::copy(&mut response.into_reader(), &mut file)?;
    }
    std::fs::rename(&tmp, dest)?;
    Ok(())
}

/// Files needed from the HF repo; missing ones are downloaded once.
#[cfg(feature = "rerank")]
fn ensure_files(dir: &PathBuf, repo: &str) -> Result<()> {
    let base = format!("https://huggingface.co/{repo}/resolve/main");
    let files = [
        "model_int8.onnx",
        "tokenizer.json",
        "onnx_config.json",
        "1_Dense/model.safetensors",
        "2_Dense/model.safetensors",
    ];
    for file in files {
        let dest = dir.join(file);
        if dest.exists() {
            continue;
        }
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        eprintln!("semble_rs: downloading reranker model file {repo}/{file} ...");
        fetch_to(&format!("{base}/{file}"), &dest)
            .with_context(|| format!("downloading {repo}/{file}"))?;
    }
    Ok(())
}

/// Load (or fetch) the reranker once per process. `Err` carries the reason;
/// callers treat it as "rerank unavailable" and keep first-stage ordering.
#[cfg(feature = "rerank")]
fn ensure_loaded() -> Result<&'static LateOnReranker> {
    let cell = RERANKER.get_or_init(|| load().map_err(|e| format!("{e:#}")));
    cell.as_ref().map_err(|e| anyhow::anyhow!(e.clone()))
}

#[cfg(feature = "rerank")]
fn load() -> Result<LateOnReranker> {
    use tokenizers::Tokenizer;

    let repo =
        std::env::var("SEMBLE_RERANK_REPO").unwrap_or_else(|_| DEFAULT_MODEL_REPO.to_string());
    let dir = model_dir()?;
    ensure_files(&dir, &repo)?;

    let onnx_path = if dir.join("model_int8.onnx").exists() {
        dir.join("model_int8.onnx")
    } else {
        dir.join("model.onnx")
    };
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?;

    let bos_id = tokenizer
        .token_to_id("[CLS]")
        .or_else(|| tokenizer.token_to_id("<s>"))
        .context("no bos token in tokenizer")? as u32;
    let eos_id = tokenizer
        .token_to_id("[SEP]")
        .or_else(|| tokenizer.token_to_id("</s>"))
        .context("no eos token in tokenizer")? as u32;
    // PyLate adds the [Q]/[D] marker tokens to the model (not the static
    // tokenizer.json) at load time; their ids live in onnx_config.json.
    let onnx_config: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("onnx_config.json"))
            .context("onnx_config.json missing")?,
    )?;
    let cfg_id = |key: &str| -> Option<u32> {
        onnx_config.get(key).and_then(serde_json::Value::as_u64).map(|v| v as u32)
    };
    let query_prefix_id = cfg_id("query_prefix_id")
        .or_else(|| tokenizer.token_to_id("[Q]"))
        .context("no [Q] prefix id (onnx_config.json or tokenizer)")?;
    let document_prefix_id = cfg_id("document_prefix_id")
        .or_else(|| tokenizer.token_to_id("[D]"))
        .context("no [D] prefix id (onnx_config.json or tokenizer)")?;
    let skiplist = SKIPLIST_WORDS
        .iter()
        .filter_map(|w| tokenizer.token_to_id(w))
        .collect::<HashSet<_>>();

    // Sequence budgets from PyLate: prefix occupies one slot.
    let query_length = 256;
    let document_length = 2048;

    // Dense projection weights, used when the ONNX graph emits backbone-hidden
    // states (256) instead of the final 48-dim embeddings.
    let dense1 = load_dense_weight(&dir.join("1_Dense/model.safetensors"))?;
    let dense2 = load_dense_weight(&dir.join("2_Dense/model.safetensors"))?;

    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 4))
        .unwrap_or(2);
    // ort's builder methods carry the builder in their error payload, which
    // is not Send/Sync; flatten each step to a formatted anyhow error.
    fn plain<T, E: std::fmt::Display>(r: Result<T, E>) -> Result<T> {
        r.map_err(|e| anyhow::anyhow!("{e}"))
    }
    let builder = plain(ort::session::Session::builder())?;
    let builder = plain(builder.with_optimization_level(
        ort::session::builder::GraphOptimizationLevel::Level3,
    ))?;
    let mut builder = plain(builder.with_intra_threads(threads))?;
    let session = plain(builder.commit_from_file(&onnx_path))?;

    let model_name = repo;
    Ok(LateOnReranker {
        session: std::sync::Mutex::new(session),
        tokenizer,
        dense1,
        dense2,
        query_prefix_id,
        document_prefix_id,
        bos_id,
        eos_id,
        skiplist,
        query_length,
        document_length,
        embed_dim: 48,
        model_name,
    })
}

/// Read `[out_features, in_features]` weight from a Dense module's
/// safetensors file (sentence-transformers Dense stores `linear.weight`).
#[cfg(feature = "rerank")]
fn load_dense_weight(path: &PathBuf) -> Result<Option<Vec<f32>>> {
    if !path.exists() {
        return Ok(None);
    }
    let bytes = std::fs::read(path)?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    let view = tensors
        .tensors()
        .into_iter()
        .find(|(name, _)| name.ends_with("weight"))
        .map(|(_, v)| v)
        .context("no weight tensor in Dense safetensors")?;
    let shape = view.shape().to_vec();
    anyhow::ensure!(shape.len() == 2, "Dense weight rank {shape:?} != 2");
    let data: Vec<f32> = match view.dtype() {
        safetensors::Dtype::F32 => view
            .data()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        safetensors::Dtype::F16 => view
            .data()
            .chunks_exact(2)
            .map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        other => anyhow::bail!("unsupported Dense weight dtype {other:?}"),
    };
    Ok(Some(data))
}

#[cfg(feature = "rerank")]
fn half_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    match exp {
        0 => sign * (frac as f32) * 2f32.powi(-24),
        0x1F if frac == 0 => sign * f32::INFINITY,
        0x1F => f32::NAN,
        _ => f32::from_bits((h as u32 & 0x8000) << 16 | ((exp + 112) << 23) | (frac << 13)),
    }
}

#[cfg(feature = "rerank")]
impl LateOnReranker {
    /// Token ids for one input: `[bos, prefix, tokens..., eos]` truncated to
    /// the PyLate budget (length includes the prefix slot).
    fn encode_ids(&self, text: &str, is_query: bool) -> Vec<u32> {
        let budget = if is_query {
            self.query_length
        } else {
            self.document_length
        };
        let body_budget = budget.saturating_sub(3).max(1);
        let encoding = self
            .tokenizer
            .encode(text, false)
            .unwrap_or_else(|_| tokenizers::Encoding::default());
        let mut ids: Vec<u32> = encoding
            .get_ids()
            .iter()
            .take(body_budget)
            .copied()
            .collect();
        let mut out = Vec::with_capacity(ids.len() + 3);
        out.push(self.bos_id);
        out.push(if is_query {
            self.query_prefix_id
        } else {
            self.document_prefix_id
        });
        out.append(&mut ids);
        out.push(self.eos_id);
        out
    }

    /// Run the ONNX graph and return per-token embeddings, L2-normalized,
    /// with skiplist ids dropped for documents. Returns (n_tokens, dim).
    fn embed(&self, ids: &[u32], is_query: bool) -> Result<Vec<f32>> {
        let len = ids.len();
        let ids_i64: Vec<i64> = ids.iter().map(|&i| i as i64).collect();
        let mask: Vec<i64> = vec![1i64; len];
        let mut session = self
            .session
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let outputs = session.run(ort::inputs![
            "input_ids" => ort::value::Tensor::from_array(([1usize, len], ids_i64))?,
            "attention_mask" => ort::value::Tensor::from_array(([1usize, len], mask))?,
        ])?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        // shape [1, seq, d]
        let shape: Vec<i64> = shape.iter().copied().collect();
        let seq = shape.get(1).copied().unwrap_or(len as i64) as usize;
        let dim = shape.get(2).copied().unwrap_or(0) as usize;
        anyhow::ensure!(dim > 0, "ONNX output has no feature dim");
        let mut flat: Vec<f32> = data.to_vec();
        if let (Some(d1), Some(d2)) = (&self.dense1, &self.dense2) {
            if dim != self.embed_dim {
                // Transformer-only graph: apply 1_Dense [512,256] then 2_Dense [48,512].
                let h1 = matvec(d1, 512, &flat);
                let h2 = matvec(d2, 48, &h1);
                flat = h2;
            }
        }
        let dim = flat.len() / seq.max(1);
        let mut kept: Vec<f32> = Vec::new();
        for t in 0..seq {
            let token_id = ids.get(t).copied().unwrap_or(u32::MAX);
            if !is_query && self.skiplist.contains(&token_id) {
                continue;
            }
            let row = &flat[t * dim..(t + 1) * dim];
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm > 0.0 {
                kept.extend(row.iter().map(|v| v / norm));
            }
        }
        Ok(kept)
    }

    /// MaxSim(query, doc) per doc: sum over query token vectors of the max dot
    /// product against the document's token vectors.
    fn score(&self, query: &str, docs: &[&str]) -> Result<Vec<f32>> {
        let q_ids = self.encode_ids(query, true);
        let q = self.embed(&q_ids, true)?;
        let qdim = self.embed_dim;
        anyhow::ensure!(!q.is_empty(), "query produced no embeddings");
        let mut scores = Vec::with_capacity(docs.len());
        for doc in docs {
            let d_ids = self.encode_ids(doc, false);
            let d = self.embed(&d_ids, false)?;
            if d.is_empty() {
                scores.push(0.0);
                continue;
            }
            let mut total = 0.0f32;
            for qt in 0..q.len() / qdim {
                let qv = &q[qt * qdim..(qt + 1) * qdim];
                let mut best = f32::NEG_INFINITY;
                for dt in 0..d.len() / qdim {
                    let dv = &d[dt * qdim..(dt + 1) * qdim];
                    let dot: f32 = qv.iter().zip(dv).map(|(a, b)| a * b).sum();
                    if dot > best {
                        best = dot;
                    }
                }
                total += best;
            }
            scores.push(total);
        }
        Ok(scores)
    }
}

/// y = W x for a row-major [out, in] weight, x holding `seq` rows of
/// `in_features` values each.
#[cfg(feature = "rerank")]
fn matvec(w: &[f32], out_dim: usize, x: &[f32]) -> Vec<f32> {
    let in_features = (w.len() / out_dim.max(1)).max(1);
    let seq = x.len() / in_features;
    let mut out = vec![0.0f32; seq * out_dim];
    for s in 0..seq {
        let xv = &x[s * in_features..(s + 1) * in_features];
        for (o, row) in w.chunks_exact(in_features).enumerate() {
            out[s * out_dim + o] = row.iter().zip(xv).map(|(a, b)| a * b).sum::<f32>();
        }
    }
    out
}

/// Rerank search results in place. Returns `Some(RerankInfo)` when reranking
/// happened, `None` when it was skipped (disabled, CJK query, no candidates)
/// or unavailable (model load/inference failure -> first stage stands).
pub fn rerank_results(
    query: &str,
    results: &mut Vec<crate::types::SearchResult>,
    top_k: usize,
) -> Option<RerankInfo> {
    #[cfg(feature = "rerank")]
    {
        if results.is_empty() {
            return None;
        }
        let reranker = match ensure_loaded() {
            Ok(r) => r,
            Err(error) => {
                // State the failure once per process: silent fallback would
                // make "rerank on" indistinguishable from rerank applied.
                static LOGGED: OnceLock<()> = OnceLock::new();
                if LOGGED.set(()).is_ok() {
                    eprintln!("semble_rs: reranker unavailable, first-stage ordering kept: {error}");
                }
                return None;
            }
        };
        let started = std::time::Instant::now();
        let pool = results.len();
        let scores = {
            let docs: Vec<&str> = results
                .iter()
                .map(|r| r.chunk.content.as_str())
                .collect();
            match reranker.score(query, &docs) {
                Ok(scores) => scores,
                Err(_) => return None,
            }
        };
        // Stable order by rerank score, best first; ties keep first-stage rank.
        let mut paired: Vec<(f32, crate::types::SearchResult)> =
            scores.into_iter().zip(results.drain(..)).collect();
        paired.sort_by(|a, b| {
            b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
        });
        paired.truncate(top_k.max(1));
        // MaxSim sums are not comparable with first-stage numbers: rescale to
        // [0, 1] descending so consumers keep a monotone ranking.
        let max = paired.first().map(|(s, _)| *s).unwrap_or(0.0);
        let min = paired.last().map(|(s, _)| *s).unwrap_or(0.0);
        let span = (max - min).max(1e-6);
        for (score, result) in paired.iter_mut() {
            let normalized = (*score - min) / span;
            result.score = f64::from(normalized).max(0.0);
        }
        *results = paired.into_iter().map(|(_, r)| r).collect();
        return Some(RerankInfo {
            model: reranker.model_name.clone(),
            pool,
            elapsed_ms: started.elapsed().as_millis(),
        });
    }
    #[cfg(not(feature = "rerank"))]
    {
        let _ = (query, results, top_k);
        None
    }
}

/// Mode-aware entry point shared by the MCP server and the CLI:
/// - "off": never rerank
/// - "on": always rerank (overrides the CJK gate)
/// - "auto" (default): rerank unless the query is CJK (measured policy)
pub fn apply_rerank(
    query: &str,
    results: &mut Vec<crate::types::SearchResult>,
    top_k: usize,
    mode: &str,
) -> Option<RerankInfo> {
    match mode {
        "off" => None,
        // "on" overrides the CJK gate; "auto" applies the measured policy.
        "on" => rerank_results(query, results, top_k),
        _ if contains_cjk(query) => None,
        _ => rerank_results(query, results, top_k),
    }
}

/// Stage the model in the background at server startup so the first reranked
/// query does not pay the download/load. Errors are swallowed here and
/// reported on first use instead.
pub fn preload() {
    #[cfg(feature = "rerank")]
    {
        let _ = ensure_loaded();
    }
    #[cfg(not(feature = "rerank"))]
    {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cjk_gate_matches_policy() {
        assert!(contains_cjk("검색 결과 필터링"));
        assert!(contains_cjk("发运单 scoring"));
        assert!(!contains_cjk("BM25 scoring"));
        assert!(!contains_cjk("parse config file"));
    }
}
