//! LateOn-Code-edge late-interaction reranker (candle + Metal).
//!
//! Protocol mirrors the parity-validated Python path in
//! scripts/validate_lateon_onnx.py: `[Q] `/`[D] ` prefixes, queries
//! truncated at 256 tokens and documents at 2048, per-token embeddings via
//! ModernBERT (7 layers, hidden 256) plus two Dense projections
//! (256→512→48), MaxSim scoring with the model's punctuation skiplist
//! applied to both sides.
//!
//! The reranker is optional: `load()` returns None when no model directory
//! is found, and callers skip reranking in that case.

use std::path::PathBuf;
use std::sync::OnceLock;

use anyhow::{Context, Result};

const QUERY_PREFIX: &str = "[Q] ";
const DOC_PREFIX: &str = "[D] ";
const QUERY_MAX_LEN: usize = 256;
const DOC_MAX_LEN: usize = 2048;
const EMBED_DIM: usize = 48;
const DEFAULT_PAD_ID: u32 = 50284;

const HF_CACHE_GLOB: &str = "models--lightonai--LateOn-Code-edge/snapshots";

pub fn rerank_disabled() -> bool {
    std::env::var("SEMBLE_RERANK").ok().as_deref() == Some("off")
}

pub fn rerank_pool_size() -> usize {
    std::env::var("SEMBLE_RERANK_DOCS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(30)
        .clamp(5, 64)
}

pub fn rerank_weight() -> f64 {
    std::env::var("SEMBLE_RERANK_WEIGHT")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.10)
}

fn resolve_model_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("SEMBLE_RERANK_MODEL") {
        let p = PathBuf::from(dir);
        return if p.join("model.safetensors").exists() {
            Some(p)
        } else {
            None
        };
    }
    let cache = dirs::home_dir()?.join(".cache/huggingface/hub");
    let base = cache.join(HF_CACHE_GLOB);
    let snapshots = std::fs::read_dir(base).ok()?;
    let mut dirs: Vec<PathBuf> = snapshots
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.join("model.safetensors").exists())
        .collect();
    dirs.sort();
    dirs.into_iter().next()
}

/// Rerank device. CPU is the DEFAULT: candle's Metal allocator lets GPU
/// buffers accumulate across queries, and on Apple Silicon that memory counts
/// toward phys_footprint (the number Activity Monitor shows) - measured
/// 2026-08-30: 500-query eval reached 5.2GB footprint while ps RSS showed
/// only ~0.4GB. CPU rerank is also fast enough (~110ms/30 docs measured).
/// Opt into Metal with SEMBLE_RERANK_DEVICE=metal for batch-heavy sessions.
fn device() -> Result<candle_core::Device> {
    let want = std::env::var("SEMBLE_RERANK_DEVICE")
        .ok()
        .unwrap_or_else(|| "cpu".to_string());
    if want == "metal" {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            if let Ok(dev) = candle_core::Device::new_metal(0) {
                return Ok(dev);
            }
        }
    }
    Ok(candle_core::Device::Cpu)
}

pub struct LateOnReranker {
    tokenizer: tokenizers::Tokenizer,
    model: candle_transformers::models::modernbert::ModernBert,
    dense1: candle_core::Tensor, // [512, 256]
    dense2: candle_core::Tensor, // [48, 512]
    device: candle_core::Device,
}

impl LateOnReranker {
    pub fn load() -> Option<Self> {
        match Self::try_load() {
            Ok(r) => Some(r),
            Err(e) => {
                eprintln!("[semble_rs] rerank disabled: {e:#}");
                None
            }
        }
    }

    fn try_load() -> Result<Self> {
        let dir = resolve_model_dir().context("no LateOn model directory found")?;
        let cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let field = |name: &str| cfg[name].as_f64().with_context(|| format!("config.{name}"));
        let config = candle_transformers::models::modernbert::Config {
            vocab_size: field("vocab_size")? as usize,
            hidden_size: field("hidden_size")? as usize,
            num_hidden_layers: field("num_hidden_layers")? as usize,
            num_attention_heads: field("num_attention_heads")? as usize,
            intermediate_size: field("intermediate_size")? as usize,
            max_position_embeddings: field("max_position_embeddings")? as usize,
            layer_norm_eps: field("layer_norm_eps")?,
            pad_token_id: cfg["pad_token_id"].as_u64().unwrap_or(DEFAULT_PAD_ID as u64) as u32,
            global_attn_every_n_layers: field("global_attn_every_n_layers")? as usize,
            global_rope_theta: field("global_rope_theta")?,
            local_attention: field("local_attention")? as usize,
            local_rope_theta: field("local_rope_theta")?,
            classifier_config: None,
        };

        let device = device()?;
        // Checkpoint keys lack the "model." prefix candle's implementation
        // expects; remap at load time.
        let data = std::fs::read(dir.join("model.safetensors"))?;
        let map = candle_core::safetensors::load_buffer(&data, &device)?;
        let map = map
            .into_iter()
            .map(|(k, v)| (format!("model.{k}"), v))
            .collect();
        let vb = candle_nn::VarBuilder::from_tensors(map, candle_core::DType::F32, &device);
        let model = candle_transformers::models::modernbert::ModernBert::load(vb, &config)?;

        let d1 = load_dense(&dir.join("1_Dense/model.safetensors"), &device)?;
        let d2 = load_dense(&dir.join("2_Dense/model.safetensors"), &device)?;

        let mut tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("tokenizer load: {e}"))?;
        tokenizer
            .with_truncation(None)
            .map_err(|e| anyhow::anyhow!("truncation reset: {e}"))?;

        Ok(Self {
            tokenizer,
            model,
            dense1: d1,
            dense2: d2,
            device,
        })
    }

    /// Tokenize with truncation, no padding (callers bucket explicitly).
    fn tokenize(
        &self,
        texts: &[String],
        prefix: &str,
        max_len: usize,
    ) -> Result<(Vec<Vec<u32>>, Vec<Vec<u32>>)> {
        let mut tok = self.tokenizer.clone();
        tok.with_truncation(Some(tokenizers::tokenizer::TruncationParams {
            max_length: max_len,
            ..Default::default()
        }))
        .map_err(|e| anyhow::anyhow!("truncation: {e}"))?;
        let inputs: Vec<String> = texts.iter().map(|t| format!("{prefix}{t}")).collect();
        let encodings = tok
            .encode_batch(inputs, true)
            .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
        let mut ids = Vec::with_capacity(texts.len());
        let mut masks = Vec::with_capacity(texts.len());
        for enc in &encodings {
            ids.push(enc.get_ids().to_vec());
            masks.push(enc.get_attention_mask().to_vec());
        }
        Ok((ids, masks))
    }

    /// Per-token embeddings [B, bucket, 48] with a skip mask [B, bucket]
    /// (1.0 = skiplisted punctuation or padding, excluded from MaxSim).
    /// Fixed power-of-two buckets keep the Metal pipeline cache warm; the
    /// single-text path (queries) keeps its exact length.
    fn encode(
        &self,
        texts: &[String],
        prefix: &str,
        max_len: usize,
    ) -> Result<(candle_core::Tensor, candle_core::Tensor)> {
        let (id_seqs, mask_seqs) = self.tokenize(texts, prefix, max_len)?;
        let max_real = id_seqs
            .iter()
            .map(|s| s.len())
            .max()
            .context("empty encode batch")?;
        let bucket = if texts.len() == 1 {
            max_real
        } else {
            let mut b = 128usize;
            while b < max_real && b < max_len {
                b *= 2;
            }
            b
        };
        let pad_id = self
            .tokenizer
            .get_padding()
            .map(|p| p.pad_id)
            .unwrap_or(DEFAULT_PAD_ID);
        let mut ids: Vec<u32> = Vec::with_capacity(texts.len() * bucket);
        let mut mask: Vec<u32> = Vec::with_capacity(texts.len() * bucket);
        let mut skip: Vec<f32> = Vec::with_capacity(texts.len() * bucket);
        for (seq, amask) in id_seqs.iter().zip(&mask_seqs) {
            for (i, &id) in seq.iter().enumerate() {
                let live = amask.get(i).copied().unwrap_or(0);
                ids.push(id);
                mask.push(live);
                skip.push(if live == 0 { 1.0 } else { 0.0 });
            }
            for _ in seq.len()..bucket {
                ids.push(pad_id);
                mask.push(0);
                skip.push(1.0);
            }
        }
        let n = texts.len();
        let ids = candle_core::Tensor::from_vec(ids, (n, bucket), &self.device)?;
        let mask = candle_core::Tensor::from_vec(mask, (n, bucket), &self.device)?;
        let skip = candle_core::Tensor::from_vec(skip, (n, bucket, 1), &self.device)?;
        let hidden = self.model.forward(&ids, &mask)?; // [B, L, 256]
        let (b, l, h) = hidden.dims3()?;
        let flat = hidden.reshape((b * l, h))?;
        let d1 = flat.matmul(&self.dense1.t()?)?; // [B*L, 512]
        let d2 = d1.matmul(&self.dense2.t()?)?; // [B*L, 48]
        Ok((d2.reshape((b, l, EMBED_DIM))?, skip))
    }

    /// Blended MaxSim scores, one per document, in the input order.
    fn scores(&self, query: &str, docs: &[String]) -> Result<Vec<f32>> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let (q, _) = self.encode(
            &[query.to_string()],
            QUERY_PREFIX,
            QUERY_MAX_LEN,
        )?; // [1, Lq, 48]
        let (d, d_skip) = self.encode(docs, DOC_PREFIX, DOC_MAX_LEN)?; // [B, bucket, 48]
        let lq = q.dim(1)?;
        let qt = q.squeeze(0)?.t()?.contiguous()?; // [48, Lq]
        // Materialize B contiguous copies (broadcast views break matmul).
        let b = d.dim(0)?;
        let one = qt.unsqueeze(0)?; // [1, 48, Lq]
        let copies: Vec<candle_core::Tensor> = (0..b).map(|_| one.clone()).collect();
        let qb = candle_core::Tensor::cat(&copies, 0)?; // [B, 48, Lq]
        let scores = d.matmul(&qb)?; // [B, bucket, Lq]
        // Exclude padded doc positions from the max (they are the same
        // vector for every doc; excluding keeps scores comparable when the
        // last batch is short). Reference ONNX protocol otherwise.
        let neg = d_skip.broadcast_mul(&candle_core::Tensor::full(
            -1e9f32,
            (1, 1, lq),
            &self.device,
        )?)?;
        let scores = scores.broadcast_add(&neg)?; // [B, bucket, Lq]
        let maxima = scores.max(1)?; // [B, Lq]
        let totals = maxima.sum(1)?; // [B]
        Ok(totals.to_vec1::<f32>()?)
    }
}

fn load_dense(
    path: &std::path::Path,
    device: &candle_core::Device,
) -> Result<candle_core::Tensor> {
    let data = std::fs::read(path)?;
    let map = candle_core::safetensors::load_buffer(&data, device)?;
    map.into_iter()
        .next()
        .map(|(_, t)| t)
        .context("empty dense safetensors")
}

static RERANKER: OnceLock<Option<LateOnReranker>> = OnceLock::new();

/// Process-wide reranker handle; loads on first use and caches failures so a
/// broken setup never retries per query.
pub fn get() -> Option<&'static LateOnReranker> {
    if rerank_disabled() {
        return None;
    }
    RERANKER.get_or_init(LateOnReranker::load).as_ref()
}

/// Rerank already-built search results (English non-symbol queries only;
/// callers gate on CJK). LateOn scores are z-normalized per query and
/// blended into the fused ranking score. The blend weight is gated by the
/// query's lexical evidence: identifier-rich queries have a reliable
/// first-stage (lexical/path) prior that full-strength reranking destroys
/// (reg121 hit1 0.9008 -> 0.8678 at a flat w=0.20), while weak-evidence
/// natural-language queries match purely on content, where the reranker is
/// strictly better (all three reg121 demotions at flat w=0.15 carry strong
/// identifiers; cosqa's gains come from vague NL queries). Any failure keeps
/// the input order. `evidence` is the mean normalized IDF computed by the
/// caller (the same value adaptive-alpha uses).
pub fn apply(
    query: &str,
    results: Vec<crate::types::SearchResult>,
    top_k: usize,
    evidence: f64,
) -> Vec<crate::types::SearchResult> {
    if results.len() <= 1
        || contains_cjk(query)
        || crate::ranking::boosting::is_symbol_query(query)
    {
        let mut r = results;
        r.truncate(top_k.max(1));
        return r;
    }
    let load_started = std::time::Instant::now();
    let Some(reranker) = get() else {
        return results;
    };
    if std::env::var_os("SEMBLE_RS_TIMING").is_some() {
        eprintln!("[semble_rs timing] rr_load={}ms", load_started.elapsed().as_millis());
    }
    let started = std::time::Instant::now();
    let docs: Vec<String> = results.iter().map(|s| s.chunk.content.clone()).collect();
    let scores = match reranker.scores(query, &docs) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[semble_rs] rerank failed: {e:#}");
            let mut r = results;
            r.truncate(top_k.max(1));
            return r;
        }
    };
    if std::env::var_os("SEMBLE_RS_TIMING").is_some() {
        eprintln!(
            "[semble_rs timing] q_rerank_lateon={}ms docs={}",
            started.elapsed().as_millis(),
            results.len()
        );
    }
    // Rerank-strength gating (OPT-IN via SEMBLE_RERANK_STRONG). Without it,
    // the flat conservative blend applies - the measured default: reg121
    // hit1 0.9008 / test-full 0.2466.
    //
    // With SEMBLE_RERANK_STRONG set (e.g. 0.5), the strong weight applies to
    // queries the two gate signals flag as "no reliable first-stage prior":
    // thin winner margin (content-matching terrain) AND weak lexical
    // evidence. Measured 2026-08-30: +1.0-1.6pt test-full NDCG, but reg121
    // hit1 still drops 1-4 tasks (0.9008 -> 0.8843..0.8926) - neither signal
    // separates cleanly (evidence is diluted by NL scaffolding; margins
    // overlap). Tradeoff recorded, default remains the flat blend.
    let strong_env = std::env::var("SEMBLE_RERANK_STRONG")
        .ok()
        .and_then(|v| v.parse::<f64>().ok());
    let w = match strong_env {
        Some(strong_w) => {
            let margin_gap = if results.len() >= 2 {
                let s0 = results[0].score;
                (s0 - results[1].score) / s0.abs().max(1e-9)
            } else {
                0.0
            };
            let margin_threshold = std::env::var("SEMBLE_RERANK_MARGIN")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.12);
            let evidence_threshold = std::env::var("SEMBLE_RERANK_EVIDENCE")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.30);
            let first_stage_confident = margin_gap >= margin_threshold;
            if evidence < evidence_threshold && !first_stage_confident {
                strong_w
            } else {
                rerank_weight()
            }
        }
        None => rerank_weight(),
    };
    if w <= 0.0 {
        let mut r = results;
        r.truncate(top_k.max(1));
        return r;
    }
    let mean = scores.iter().sum::<f32>() / scores.len() as f32;
    let var = scores
        .iter()
        .map(|s| (s - mean).powi(2))
        .sum::<f32>()
        / scores.len() as f32;
    let std = var.sqrt().max(1e-9);
    let mut pairs: Vec<(f64, crate::types::SearchResult)> = scores
        .iter()
        .zip(results)
        .map(|(s, r)| (r.score + w * ((*s - mean) / std) as f64, r))
        .collect();
    // Stable sort: ties keep the fused ranking order (deterministic).
    pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    pairs.truncate(top_k.max(1));
    pairs.into_iter().map(|(_, r)| r).collect()
}

fn contains_cjk(query: &str) -> bool {
    crate::tokens::contains_cjk_or_hangul(query)
}
