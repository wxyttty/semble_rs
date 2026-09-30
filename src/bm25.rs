use rayon::prelude::*;
use std::collections::HashMap;
use std::fs;
use std::io::{Cursor, Read};
use std::path::Path;

struct TermRecord {
    term: String,
    idf: f64,
    offset: u32,
    len: u32,
}

pub struct Bm25Index {
    /// Terms sorted lexicographically; postings live in `postings_flat`.
    /// Sorted-order lookup replaces a per-term `Vec` map: warm loads build
    /// one flat buffer instead of millions of small allocations, and term
    /// search is a binary search (query-side token counts are tiny).
    terms: Vec<TermRecord>,
    /// Flat posting entries, doc-id ascending within each term's range.
    postings_flat: Vec<(u32, f32)>,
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
        let doc_lengths: Vec<f32> = documents.iter().map(|d| d.len() as f32).collect();

        // Per-batch partial maps built in parallel, merged in batch order so
        // each term's posting list stays doc-id ascending - identical to the
        // sequential build. df is the posting-list length by construction.
        let threads = rayon::current_num_threads().max(1).min(8);
        let batch = (num_docs / threads).clamp(64, 8192).max(1);
        let partials: Vec<HashMap<String, Vec<(u32, f32)>>> = documents
            .par_chunks(batch)
            .enumerate()
            .map(|(batch_idx, docs)| {
                let mut postings: HashMap<String, Vec<(u32, f32)>> = HashMap::new();
                for (j, tokens) in docs.iter().enumerate() {
                    let doc_id = (batch_idx * batch + j) as u32;
                    let mut tf: HashMap<&str, f32> = HashMap::new();
                    for token in tokens {
                        *tf.entry(token.as_str()).or_default() += 1.0;
                    }
                    for (term, freq) in tf {
                        postings
                            .entry(term.to_string())
                            .or_default()
                            .push((doc_id, freq));
                    }
                }
                postings
            })
            .collect();
        let mut postings: HashMap<String, Vec<(u32, f32)>> = HashMap::new();
        for part in partials {
            for (term, mut list) in part {
                postings.entry(term).or_default().append(&mut list);
            }
        }
        Self::finalize(num_docs, doc_lengths, postings)
    }

    /// Streaming build: tokenizes each document on demand inside its parallel
    /// batch instead of materializing the whole corpus' token vectors first.
    /// Measured 2026-08-30 on a 241k-chunk repo: the materialized
    /// Vec<Vec<String>> peaked at ~1.2GB resident; streaming keeps only one
    /// batch worth of tokens alive. Batch order mirrors `new`, so posting
    /// lists stay doc-id ascending and the CSR layout is identical.
    pub fn build_streaming<F>(num_docs: usize, doc_tokens: F) -> Self
    where
        F: Fn(usize) -> Vec<String> + Sync + Send,
    {
        let threads = rayon::current_num_threads().max(1).min(8);
        let batch = (num_docs / threads).clamp(64, 8192).max(1);
        let partials: Vec<(HashMap<String, Vec<(u32, f32)>>, Vec<f32>)> =
            (0..num_docs.div_ceil(batch))
                .into_par_iter()
                .map(|batch_idx| {
                    let start = batch_idx * batch;
                    let end = (start + batch).min(num_docs);
                    let mut postings: HashMap<String, Vec<(u32, f32)>> = HashMap::new();
                    let mut lengths: Vec<f32> = Vec::with_capacity(end - start);
                    for doc_id in start..end {
                        let tokens = doc_tokens(doc_id);
                        lengths.push(tokens.len() as f32);
                        let mut tf: HashMap<&str, f32> = HashMap::new();
                        for token in &tokens {
                            *tf.entry(token.as_str()).or_default() += 1.0;
                        }
                        for (term, freq) in tf {
                            postings
                                .entry(term.to_string())
                                .or_default()
                                .push((doc_id as u32, freq));
                        }
                    }
                    (postings, lengths)
                })
                .collect();
        let mut doc_lengths: Vec<f32> = Vec::with_capacity(num_docs);
        let mut postings: HashMap<String, Vec<(u32, f32)>> = HashMap::new();
        for (part, lengths) in partials {
            doc_lengths.extend_from_slice(&lengths);
            for (term, mut list) in part {
                postings.entry(term).or_default().append(&mut list);
            }
        }
        Self::finalize(num_docs, doc_lengths, postings)
    }

    /// Shared post-processing for both builders: hapax/q exponent, RSJ IDF,
    /// and the sorted-term CSR flatten. `postings` must hold every term with
    /// doc-id ascending lists (both builders merge partials in batch order).
    fn finalize(
        num_docs: usize,
        doc_lengths: Vec<f32>,
        postings: HashMap<String, Vec<(u32, f32)>>,
    ) -> Self {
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
        let total_df: usize = postings.values().map(Vec::len).sum();
        let hapax_docs: usize = postings.values().filter(|list| list.len() == 1).count();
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

        // Flatten into the sorted-term CSR layout.
        let mut term_names: Vec<String> = postings.keys().cloned().collect();
        term_names.sort();
        let mut terms: Vec<TermRecord> = Vec::with_capacity(term_names.len());
        let mut postings_flat: Vec<(u32, f32)> = Vec::new();
        for term in term_names {
            let list = postings.get(&term).expect("term from its own map");
            let offset = postings_flat.len() as u32;
            postings_flat.extend_from_slice(list);
            let doc_freq = list.len();
            let n = num_docs as f64;
            let dfv = doc_freq as f64;
            let odds = (n - dfv + 0.5) / (dfv + 0.5);
            let idf_val = rsj_q(odds).max(0.0) + 1.0;
            terms.push(TermRecord {
                term,
                idf: idf_val,
                offset,
                len: doc_freq as u32,
            });
        }

        Self {
            terms,
            postings_flat,
            doc_lengths,
            avg_dl,
            num_docs,
            k1: 1.5,
            b: 0.75,
            q,
        }
    }

    fn find_term(&self, token: &str) -> Option<&TermRecord> {
        self.terms
            .binary_search_by(|record| record.term.as_str().cmp(token))
            .ok()
            .map(|idx| &self.terms[idx])
    }

    pub fn get_scores(&self, query_tokens: &[String], weight_mask: Option<&[bool]>) -> Vec<f32> {
        let mut scores = vec![0.0f32; self.num_docs];

        for token in query_tokens {
            let Some(record) = self.find_term(token.as_str()) else {
                continue;
            };
            let idf = record.idf as f32;
            let start = record.offset as usize;
            let end = start + record.len as usize;
            for &(doc_id, tf) in &self.postings_flat[start..end] {
                if let Some(mask) = weight_mask {
                    if doc_id as usize >= mask.len() || !mask[doc_id as usize] {
                        continue;
                    }
                }

                let dl = self.doc_lengths[doc_id as usize];
                let tf_component = (tf * (self.k1 + 1.0))
                    / (tf + self.k1 * (1.0 - self.b + self.b * dl / self.avg_dl));
                scores[doc_id as usize] += idf * tf_component;
            }
        }

        scores
    }

    /// Document ids containing `term` (postings lookup, O(log n) + list len).
    /// Terms are the lowercased tokens produced by `tokenize`.
    pub fn documents_with(&self, term: &str) -> Vec<usize> {
        self.find_term(term)
            .map(|record| {
                let start = record.offset as usize;
                self.postings_flat[start..start + record.len as usize]
                    .iter()
                    .map(|(id, _)| *id as usize)
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn num_docs(&self) -> usize {
        self.num_docs
    }

    /// IDF weight of a token as computed at index time. Exposed for region
    /// refinement so lexical anchors can be weighted by corpus rarity without
    /// duplicating the document-frequency statistics.
    pub fn idf_of(&self, term: &str) -> Option<f64> {
        self.find_term(term).map(|record| record.idf)
    }

    /// Document frequency of a term (posting-list length), for spell-correction
    /// candidate ranking: between equally-distant corrections prefer the term
    /// the corpus actually uses.
    pub fn df_of(&self, term: &str) -> Option<usize> {
        self.find_term(term).map(|record| record.len as usize)
    }

    /// Highest IDF in the vocabulary: the rarity ceiling used to weight
    /// query tokens the corpus never mentions (a concept the codebase does
    /// not contain is the strongest evidence a wrong answer cannot cover).
    pub fn max_idf(&self) -> Option<f64> {
        self.terms.iter().map(|record| record.idf).fold(None, |acc: Option<f64>, x| {
            Some(match acc {
                Some(a) if a >= x => a,
                _ => x,
            })
        })
    }

    /// Lexicographically ordered vocabulary scan for fuzzy lookup. Query-side
    /// callers iterate with a length pre-filter, so returning `&str` borrows
    /// keeps this allocation-free.
    pub fn vocab(&self) -> impl Iterator<Item = &str> {
        self.terms.iter().map(|record| record.term.as_str())
    }

    /// Persist the index to a little-endian binary sidecar so warm starts skip
    /// re-tokenizing every chunk (upstream semble freezes postings to CSR for
    /// the same reason). Layout v2: magic, header, doc lengths, then sorted
    /// term records pointing into one flat posting buffer - the load side
    /// builds no per-term collections. Layout: magic, header, doc lengths,
    /// one record per sorted term (term, idf, posting range), then the flat
    /// posting list.
    pub fn save_binary(&self, path: &Path) -> std::io::Result<()> {
        use std::io::Write;

        let mut buf = Vec::new();
        buf.extend_from_slice(b"SBBM25\x02");
        buf.extend_from_slice(&(self.num_docs as u64).to_le_bytes());
        buf.extend_from_slice(&self.avg_dl.to_le_bytes());
        buf.extend_from_slice(&self.k1.to_le_bytes());
        buf.extend_from_slice(&self.b.to_le_bytes());
        buf.extend_from_slice(&self.q.to_le_bytes());
        buf.extend_from_slice(&(self.doc_lengths.len() as u64).to_le_bytes());
        for len in &self.doc_lengths {
            buf.extend_from_slice(&len.to_le_bytes());
        }
        buf.extend_from_slice(&(self.terms.len() as u64).to_le_bytes());
        for record in &self.terms {
            let bytes = record.term.as_bytes();
            buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            buf.extend_from_slice(bytes);
            buf.extend_from_slice(&record.idf.to_le_bytes());
            buf.extend_from_slice(&record.offset.to_le_bytes());
            buf.extend_from_slice(&record.len.to_le_bytes());
        }
        for (doc_id, tf) in &self.postings_flat {
            buf.extend_from_slice(&doc_id.to_le_bytes());
            buf.extend_from_slice(&tf.to_le_bytes());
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
        // v1 (\x01) sidecars carry the old per-term-Vec layout; returning
        // None makes the caller rebuild and re-save in v2.
        if &magic != b"SBBM25\x02" {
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
        let q = read_f64(&mut cur)?;
        let doc_len_len = read_u64(&mut cur)? as usize;
        let mut doc_lengths = Vec::with_capacity(doc_len_len);
        for _ in 0..doc_len_len {
            doc_lengths.push(read_f32(&mut cur)?);
        }
        let terms_len = read_u64(&mut cur)? as usize;
        let mut terms: Vec<TermRecord> = Vec::with_capacity(terms_len);
        let mut total_postings = 0usize;
        for _ in 0..terms_len {
            let tlen = read_u32(&mut cur)? as usize;
            let mut tb = vec![0u8; tlen];
            cur.read_exact(&mut tb).ok()?;
            let term = String::from_utf8(tb).ok()?;
            let idf = read_f64(&mut cur)?;
            let offset = read_u32(&mut cur)?;
            let len = read_u32(&mut cur)?;
            total_postings += len as usize;
            terms.push(TermRecord {
                term,
                idf,
                offset,
                len,
            });
        }
        let mut postings_flat: Vec<(u32, f32)> = Vec::with_capacity(total_postings);
        for _ in 0..total_postings {
            let doc_id = read_u32(&mut cur)?;
            let tf = read_f32(&mut cur)?;
            postings_flat.push((doc_id, tf));
        }
        Some(Self {
            terms,
            postings_flat,
            doc_lengths,
            avg_dl,
            num_docs,
            k1,
            b,
            q,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sequential_reference(documents: &[Vec<String>]) -> Bm25Index {
        // Pre-parallel layout: single-threaded build, identical semantics.
        let num_docs = documents.len();
        let mut postings: HashMap<String, Vec<(u32, f32)>> = HashMap::new();
        let doc_lengths: Vec<f32> = documents.iter().map(|d| d.len() as f32).collect();
        for (doc_id, tokens) in documents.iter().enumerate() {
            let doc_id = doc_id as u32;
            let mut tf: HashMap<&str, f32> = HashMap::new();
            for token in tokens {
                *tf.entry(token.as_str()).or_default() += 1.0;
            }
            for (term, freq) in tf {
                postings.entry(term.to_string()).or_default().push((doc_id, freq));
            }
        }
        let mut term_names: Vec<String> = postings.keys().cloned().collect();
        term_names.sort();
        let mut terms: Vec<TermRecord> = Vec::new();
        let mut flat: Vec<(u32, f32)> = Vec::new();
        for term in term_names {
            let list = postings.get(&term).unwrap();
            let offset = flat.len() as u32;
            flat.extend_from_slice(list);
            let dfv = list.len();
            let n = num_docs as f64;
            let odds = (n - dfv as f64 + 0.5) / (dfv as f64 + 0.5);
            terms.push(TermRecord { term, idf: odds.ln().max(0.0) + 1.0, offset, len: dfv as u32 });
        }
        let avg_dl = if num_docs > 0 { doc_lengths.iter().sum::<f32>() / num_docs as f32 } else { 0.0 };
        Bm25Index { terms, postings_flat: flat, doc_lengths, avg_dl, num_docs, k1: 1.5, b: 0.75, q: 1.0 }
    }

    #[test]
    fn parallel_build_matches_sequential() {
        // Deterministic pseudo-random corpus with skewed term frequencies.
        let mut state: u64 = 0x9E3779B97F4A7C15;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let vocab: Vec<String> = (0..200).map(|i| format!("tok{i}")).collect();
        let documents: Vec<Vec<String>> = (0..2000)
            .map(|_| {
                let len = (next() % 60) as usize + 1;
                (0..len).map(|_| vocab[(next() % 200) as usize].clone()).collect()
            })
            .collect();

        let parallel = Bm25Index::new(&documents);
        let reference = sequential_reference(&documents);

        assert_eq!(parallel.terms.len(), reference.terms.len());
        for (p, r) in parallel.terms.iter().zip(reference.terms.iter()) {
            assert_eq!(p.term, r.term);
            assert_eq!(p.idf.to_bits(), r.idf.to_bits(), "idf mismatch for {}", p.term);
            assert_eq!(p.len, r.len);
        }
        assert_eq!(parallel.postings_flat.len(), reference.postings_flat.len());
        for (p, r) in parallel.postings_flat.iter().zip(reference.postings_flat.iter()) {
            assert_eq!(p.0, r.0);
            assert_eq!(p.1.to_bits(), r.1.to_bits());
        }
        assert_eq!(parallel.avg_dl.to_bits(), reference.avg_dl.to_bits());
        assert_eq!(parallel.doc_lengths.len(), reference.doc_lengths.len());
    }

    #[test]
    fn streaming_build_matches_new() {
        let mut state: u64 = 0xDEADBEEF4C0DE;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let vocab: Vec<String> = (0..300).map(|i| format!("term{i}")).collect();
        let documents: Vec<Vec<String>> = (0..3000)
            .map(|_| {
                let len = (next() % 80) as usize + 1;
                (0..len).map(|_| vocab[(next() % 300) as usize].clone()).collect()
            })
            .collect();

        let materialized = Bm25Index::new(&documents);
        let streamed = Bm25Index::build_streaming(documents.len(), |i| documents[i].clone());

        assert_eq!(materialized.terms.len(), streamed.terms.len());
        for (m, s) in materialized.terms.iter().zip(streamed.terms.iter()) {
            assert_eq!(m.term, s.term);
            assert_eq!(m.idf.to_bits(), s.idf.to_bits(), "idf mismatch for {}", m.term);
            assert_eq!(m.offset, s.offset);
            assert_eq!(m.len, s.len);
        }
        assert_eq!(materialized.postings_flat.len(), streamed.postings_flat.len());
        for (m, s) in materialized.postings_flat.iter().zip(streamed.postings_flat.iter()) {
            assert_eq!(m.0, s.0);
            assert_eq!(m.1.to_bits(), s.1.to_bits());
        }
        assert_eq!(materialized.avg_dl.to_bits(), streamed.avg_dl.to_bits());
        assert_eq!(materialized.doc_lengths, streamed.doc_lengths);
    }
}
