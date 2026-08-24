use std::collections::HashMap;
use std::fs;
use std::io::{Cursor, Read};
use std::path::Path;

pub struct Bm25Index {
    postings: HashMap<String, Vec<(usize, f32)>>,
    idf: HashMap<String, f64>,
    doc_lengths: Vec<f32>,
    avg_dl: f32,
    num_docs: usize,
    k1: f32,
    b: f32,
    /// Tsallis q-log exponent for IDF (1.0 = classic BM25). Computed at
    /// index time from hapax density so rare identifiers separate properly
    /// under our generic tokenizer.
    pub(crate) q: f64,
}

impl Bm25Index {
    pub fn new(documents: &[Vec<String>]) -> Self {
        let num_docs = documents.len();
        let mut postings: HashMap<String, Vec<(usize, f32)>> = HashMap::new();
        let mut doc_lengths = Vec::with_capacity(num_docs);
        let mut df: HashMap<String, usize> = HashMap::new();

        for (doc_id, tokens) in documents.iter().enumerate() {
            doc_lengths.push(tokens.len() as f32);

            let mut tf: HashMap<&str, f32> = HashMap::new();
            for token in tokens {
                *tf.entry(token.as_str()).or_default() += 1.0;
            }

            for (term, freq) in tf {
                postings
                    .entry(term.to_string())
                    .or_default()
                    .push((doc_id, freq));
                *df.entry(term.to_string()).or_default() += 1;
            }
        }

        let avg_dl = if num_docs > 0 {
            doc_lengths.iter().sum::<f32>() / num_docs as f32
        } else {
            0.0
        };

        // Hapax density (fraction of terms appearing in exactly one doc)
        // drives the Tsallis q exponent: identifier-dense code corpora have
        // high hapax ratios, where the classic log-IDF under-separates rare
        // identifiers. q_pred = clamp(1 - 7.28 * h_tok); at q=1 the formula
        // below is exactly the classic BM25 IDF.
        let total_df: usize = df.values().sum();
        let hapax_docs: usize = df.values().filter(|&&d| d == 1).count();
        let h_tok = if total_df > 0 {
            hapax_docs as f64 / total_df as f64
        } else {
            0.0
        };
        // Adaptive q measured mixed on held-out repos (jcfx +2.0pt,
        // openclaw -3.4pt at the auto value): default to classic BM25 and
        // let SEMBLE_BM25_Q opt into the Tsallis exponent for experiments.
        let mut q = 1.0;
        if let Ok(override_q) = std::env::var("SEMBLE_BM25_Q") {
            if let Ok(v) = override_q.parse::<f64>() {
                q = v.clamp(0.01, 1.0);
            }
        }
        let _ = h_tok;

        // RSJ odds under the q-logarithm; +1 keeps every value positive so
        // downstream min-max normalization behaves like before.
        let rsj_q = |odds: f64| -> f64 {
            if (q - 1.0).abs() < 1e-9 {
                odds.ln()
            } else {
                ((odds.powi((1.0 - q) as i32)) - 1.0) / (1.0 - q)
            }
        };
        let idf: HashMap<String, f64> = df
            .iter()
            .map(|(term, &doc_freq)| {
                let n = num_docs as f64;
                let dfv = doc_freq as f64;
                let odds = (n - dfv + 0.5) / (dfv + 0.5);
                let idf_val = rsj_q(odds).max(0.0) + 1.0;
                (term.clone(), idf_val)
            })
            .collect();

        Self {
            postings,
            idf,
            doc_lengths,
            avg_dl,
            num_docs,
            k1: 1.5,
            b: 0.75,
            q,
        }
    }

    pub fn get_scores(&self, query_tokens: &[String], weight_mask: Option<&[bool]>) -> Vec<f32> {
        let mut scores = vec![0.0f32; self.num_docs];

        for token in query_tokens {
            let idf = match self.idf.get(token.as_str()) {
                Some(&v) => v as f32,
                None => continue,
            };

            if let Some(posting_list) = self.postings.get(token.as_str()) {
                for &(doc_id, tf) in posting_list {
                    if let Some(mask) = weight_mask {
                        if doc_id >= mask.len() || !mask[doc_id] {
                            continue;
                        }
                    }

                    let dl = self.doc_lengths[doc_id];
                    let tf_component = (tf * (self.k1 + 1.0))
                        / (tf + self.k1 * (1.0 - self.b + self.b * dl / self.avg_dl));
                    scores[doc_id] += idf * tf_component;
                }
            }
        }

        scores
    }

    /// Document ids containing `term` (postings lookup, O(1) + list len).
    /// Terms are the lowercased tokens produced by `tokenize`.
    pub fn documents_with(&self, term: &str) -> Vec<usize> {
        self.postings
            .get(term)
            .map(|list| list.iter().map(|(id, _)| *id).collect())
            .unwrap_or_default()
    }

    pub fn num_docs(&self) -> usize {
        self.num_docs
    }

    /// IDF weight of a token as computed at index time. Exposed for region
    /// refinement so lexical anchors can be weighted by corpus rarity without
    /// duplicating the document-frequency statistics.
    pub fn idf_of(&self, term: &str) -> Option<f64> {
        self.idf.get(term).copied()
    }

    /// Persist the index to a little-endian binary sidecar so warm starts skip
    /// re-tokenizing every chunk (upstream semble freezes postings to CSR for
    /// the same reason). Layout: magic, header, doc lengths, then one record
    /// per term carrying its idf and posting list.
    pub fn save_binary(&self, path: &Path) -> std::io::Result<()> {
        use std::io::Write;

        let mut buf = Vec::new();
        buf.extend_from_slice(b"SBBM25\x01");
        buf.extend_from_slice(&(self.num_docs as u64).to_le_bytes());
        buf.extend_from_slice(&self.avg_dl.to_le_bytes());
        buf.extend_from_slice(&self.k1.to_le_bytes());
        buf.extend_from_slice(&self.b.to_le_bytes());
        buf.extend_from_slice(&(self.doc_lengths.len() as u64).to_le_bytes());
        for len in &self.doc_lengths {
            buf.extend_from_slice(&len.to_le_bytes());
        }
        // Deterministic term order keeps saves reproducible for tests.
        let mut terms: Vec<(&String, &f64)> = self.idf.iter().collect();
        terms.sort_unstable_by(|a, b| a.0.cmp(b.0));
        buf.extend_from_slice(&(terms.len() as u64).to_le_bytes());
        for (term, idf) in terms {
            let bytes = term.as_bytes();
            buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            buf.extend_from_slice(bytes);
            buf.extend_from_slice(&idf.to_le_bytes());
            let plist = self.postings.get(term).map(Vec::as_slice).unwrap_or(&[]);
            buf.extend_from_slice(&(plist.len() as u32).to_le_bytes());
            for (doc_id, tf) in plist {
                buf.extend_from_slice(&(*doc_id as u32).to_le_bytes());
                buf.extend_from_slice(&tf.to_le_bytes());
            }
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("tmp");
        fs::File::create(&tmp)?.write_all(&buf)?;
        fs::rename(tmp, path)
    }

    pub fn load_binary(path: &Path) -> Option<Self> {
        let raw = fs::read(path).ok()?;
        let mut cur = Cursor::new(raw.as_slice());
        let mut magic = [0u8; 7];
        cur.read_exact(&mut magic).ok()?;
        if &magic != b"SBBM25\x01" {
            return None;
        }
        let read_u64 = |c: &mut Cursor<&[u8]>| -> Option<u64> {
            let mut b = [0u8; 8];
            c.read_exact(&mut b).ok()?;
            Some(u64::from_le_bytes(b))
        };
        let read_u32 = |c: &mut Cursor<&[u8]>| -> Option<u32> {
            let mut b = [0u8; 4];
            c.read_exact(&mut b).ok()?;
            Some(u32::from_le_bytes(b))
        };
        let read_f32 = |c: &mut Cursor<&[u8]>| -> Option<f32> {
            let mut b = [0u8; 4];
            c.read_exact(&mut b).ok()?;
            Some(f32::from_le_bytes(b))
        };
        let read_f64 = |c: &mut Cursor<&[u8]>| -> Option<f64> {
            let mut b = [0u8; 8];
            c.read_exact(&mut b).ok()?;
            Some(f64::from_le_bytes(b))
        };

        let num_docs = read_u64(&mut cur)? as usize;
        let avg_dl = read_f32(&mut cur)?;
        let k1 = read_f32(&mut cur)?;
        let b = read_f32(&mut cur)?;
        let doc_len_len = read_u64(&mut cur)? as usize;
        let mut doc_lengths = Vec::with_capacity(doc_len_len);
        for _ in 0..doc_len_len {
            doc_lengths.push(read_f32(&mut cur)?);
        }
        let terms_len = read_u64(&mut cur)? as usize;
        let mut postings: HashMap<String, Vec<(usize, f32)>> = HashMap::with_capacity(terms_len);
        let mut idf: HashMap<String, f64> = HashMap::with_capacity(terms_len);
        for _ in 0..terms_len {
            let tlen = read_u32(&mut cur)? as usize;
            let mut tb = vec![0u8; tlen];
            cur.read_exact(&mut tb).ok()?;
            let term = String::from_utf8(tb).ok()?;
            let term_idf = read_f64(&mut cur)?;
            let plen = read_u32(&mut cur)? as usize;
            let mut plist = Vec::with_capacity(plen);
            for _ in 0..plen {
                let doc_id = read_u32(&mut cur)? as usize;
                let tf = read_f32(&mut cur)?;
                plist.push((doc_id, tf));
            }
            idf.insert(term.clone(), term_idf);
            postings.insert(term, plist);
        }
        Some(Self {
            postings,
            idf,
            doc_lengths,
            avg_dl,
            num_docs,
            k1,
            b,
            q: 1.0,
        })
    }
}
