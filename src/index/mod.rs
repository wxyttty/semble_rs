mod cache;
pub mod create;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context, Result};

use crate::bm25::Bm25Index;
use crate::encoder::{SemanticIndex, StaticEncoder};
use crate::graph::DependencyGraph;
use crate::ranking::paths::{build_path_stats, PathStats};
use crate::search::search_hybrid;
use crate::stats::save_search_stats;
use crate::types::{CallType, Chunk, IndexStats, SearchResult};
use create::create_index_from_path;

use std::collections::HashSet;
use std::time::Instant;

/// Stable cache-key tag for a content scope; the cache file name and the
/// payload stamp must both change when the indexed file set changes.
fn content_scope_tag(scope: crate::file_walker::ContentScope) -> &'static str {
    match scope {
        crate::file_walker::ContentScope::All => "all",
        crate::file_walker::ContentScope::Code => "code",
        crate::file_walker::ContentScope::Docs => "docs",
    }
}

pub struct SembleIndex {
    encoder: StaticEncoder,
    bm25_index: Bm25Index,
    semantic_index: SemanticIndex,
    chunks: Vec<Chunk>,
    #[allow(dead_code)]
    root: Option<PathBuf>,
    file_sizes: HashMap<String, usize>,
    file_mapping: HashMap<String, Vec<usize>>,
    language_mapping: HashMap<String, Vec<usize>>,
    cjk_expansion: Vec<(String, Vec<String>)>,
    graph: DependencyGraph,
    /// Per-file stamps captured at index time, enabling incremental refresh.
    file_stamps: Vec<crate::index::cache::FileStamp>,
    /// Index-time corpus statistics for query-time path scoring.
    path_stats: PathStats,
}

impl SembleIndex {
    pub fn from_path(
        path: impl AsRef<Path>,
        encoder: Option<StaticEncoder>,
        extensions: Option<&HashSet<String>>,
        ignore: Option<&HashSet<String>>,
        content_scope: crate::file_walker::ContentScope,
    ) -> Result<Self> {
        let timing = std::env::var_os("SEMBLE_RS_TIMING").is_some();
        let started = Instant::now();
        // Lazy orphan sweep: throttled internally, reads only meta sidecars.
        let t_cleanup = Instant::now();
        let _ = crate::index::cache::cleanup_orphans_lazy();
        if timing {
            eprintln!("[semble_rs timing] orphan_sweep={}ms", t_cleanup.elapsed().as_millis());
        }
        let path = path.as_ref();
        if !path.exists() {
            bail!("Path does not exist: {}", path.display());
        }
        if !path.is_dir() {
            bail!("Path is not a directory: {}", path.display());
        }
        let path = path.canonicalize().context("Failed to resolve path")?;
        let encoder = match encoder {
            Some(e) => e,
            None => StaticEncoder::load(None).context("Failed to load embedding model")?,
        };
        if timing {
            eprintln!(
                "[semble_rs timing] from_path_encoder={}ms",
                started.elapsed().as_millis()
            );
        }

        let cache_path = cache::cache_path(&path, encoder.model_id(), content_scope_tag(content_scope));
        let stamp_started = Instant::now();
        let stamp = cache::source_stamp(&path, extensions, ignore, content_scope);
        if timing {
            eprintln!(
                "[semble_rs timing] source_stamp_walk={}ms files={}",
                stamp_started.elapsed().as_millis(),
                stamp.as_ref().map(|s| s.len()).unwrap_or(0)
            );
        }

        // Single load shared by the incremental check and the warm path.
        let mut first_load: Option<cache::CachedIndex> = None;
        if let Some(new_stamp) = stamp.as_ref() {
            let first_load_started = Instant::now();
            first_load = cache::load(&cache_path);
            if timing {
                eprintln!("[semble_rs timing] cache_load_1={}ms", first_load_started.elapsed().as_millis());
            }
        }

        // Incremental refresh: same model/scope but a changed file set. Patch
        // the cached payload in place and persist it, so an agent's edits
        // re-encode only the touched files instead of the whole repository.
        // After this, the normal warm path below hits naturally.
        let mut refreshed: Option<cache::CachedIndex> = None;
        if let Some(new_stamp) = stamp.as_ref() {
            if timing {
                eprintln!(
                    "[semble_rs timing] cache_present={} stamps_differ={}",
                    first_load.is_some(),
                    first_load
                        .as_ref()
                        .is_some_and(|p| p.files != *new_stamp)
                );
            }
            let stale = first_load.take().filter(|payload| {
                payload.version == cache::CACHE_VERSION
                    && payload.model_id == encoder.model_id()
                    && payload.content_scope == content_scope_tag(content_scope)
                    && payload.files != *new_stamp
            });
            if let Some(mut stale_payload) = stale {
                let refresh_started = Instant::now();
                let diff = create::diff_file_stamps(&stale_payload.files, new_stamp);
                match create::apply_incremental_refresh(
                    &path,
                    &path,
                    &cache_path,
                    &mut stale_payload,
                    new_stamp,
                    &diff,
                    &encoder,
                    timing,
                ) {
                    Ok(sidecars) => {
                        let _ = cache::save_embeddings_raw_flat(
                            &cache::embeddings_sidecar_path(&cache_path),
                            &sidecars.flat_embeddings,
                        );
                        cache::save(&cache_path, &stale_payload);
                        // Keep the freshly patched payload in memory: the warm
                        // path below would otherwise re-read what was just
                        // written.
                        refreshed = Some(stale_payload);
                        if timing {
                            eprintln!(
                                "[semble_rs timing] incremental_refresh={}ms removed={} modified={} added={} reused_rows={}",
                                refresh_started.elapsed().as_millis(),
                                diff.removed.len(),
                                diff.modified.len(),
                                diff.added.len(),
                                sidecars.reused_rows,
                            );
                        }
                    }
                    Err(e) => {
                        eprintln!("[semble_rs timing] incremental_refresh_err={}", e);
                    }
                }
            }
        }
        // Prefer the in-memory payload from the incremental pass (freshly
        // patched, already parsed); otherwise reuse first_load - parsing the
        // same 100MB+ file twice dominated large-repo warm starts.
        let mut warm_source = refreshed.or_else(|| first_load.take());
        let cached = stamp.as_ref().and_then(|stamp| {
            let mut payload = match warm_source.take() {
                Some(p) => p,
                None => cache::load(&cache_path)?,
            };
            if payload.version != cache::CACHE_VERSION
                || payload.model_id != encoder.model_id()
                || payload.content_scope != content_scope_tag(content_scope)
                || payload.files != *stamp
            {
                return None;
            }
            // Payload (bincode), BM25 postings and the embedding sidecar are
            // independent files; read them concurrently. On a 222k-chunk repo
            // this hides the two largest reads behind each other. The
            // embedding sidecar is mmapped read-only instead of copied.
            let sidecars_started = Instant::now();
            let bm25_path = cache::bm25_sidecar_path(&cache_path);
            let emb_path = cache::embeddings_sidecar_path(&cache_path);
            let (count, dim) = (payload.embedding_count, payload.embedding_dim);
            let loaded_bm25 = std::thread::scope(|scope| {
                let h_bm25 = scope.spawn(|| Bm25Index::load_binary(&bm25_path));
                h_bm25.join().unwrap_or(None)
            });
            if timing {
                eprintln!(
                    "[semble_rs timing] warm_sidecars_parallel={}ms bytes={}",
                    sidecars_started.elapsed().as_millis(),
                    std::fs::metadata(&bm25_path).map(|m| m.len()).unwrap_or(0)
                );
            }
            let semantic_index = if count > 0 {
                // Unit-norm sidecar: mmapped above 64MB (page cache serves
                // repeat queries without materializing the matrix), read into
                // memory below (mmap fault overhead loses on small files).
                SemanticIndex::from_mmap_or_read(&emb_path, count, dim).ok()?
            } else {
                SemanticIndex::from_flat(Vec::new(), 0).ok()?
            };
            let graph_started = Instant::now();
            let mut graph = payload.graph;
            graph.rebuild_reverse_index();
            if timing {
                eprintln!("[semble_rs timing] graph_rebuild={}ms", graph_started.elapsed().as_millis());
            }
            let expansion = std::mem::take(&mut payload.cjk_expansion);
            Some((payload.chunks, semantic_index, graph, loaded_bm25, expansion, payload.files.clone()))
        });

        let (bm25_index, semantic_index, chunks, graph, cjk_expansion, stamp_files) =
            if let Some((chunks, semantic_index, graph, loaded_bm25, expansion, stamp_files)) = cached {
                if timing {
                    eprintln!("[semble_rs timing] disk_cache_hit=1");
                }
                let bm25_index = match loaded_bm25 {
                    Some(index) => index,
                    None => {
                        // Sidecar missing or unreadable (e.g. cache written by
                        // an older build): rebuild once and persist for later.
                        let started = Instant::now();
                        let index = Bm25Index::build_streaming(chunks.len(), |i| {
                            crate::tokens::tokenize(&create::enrich_for_bm25_for_cache(&chunks[i]))
                        });
                        let _ = index.save_binary(&cache::bm25_sidecar_path(&cache_path));
                        if timing {
                            eprintln!(
                                "[semble_rs timing] warm_bm25_rebuild={}ms",
                                started.elapsed().as_millis(),
                            );
                        }
                        index
                    }
                };
                (bm25_index, semantic_index, chunks, graph, expansion, stamp_files)
            } else {
                if timing {
                    eprintln!("[semble_rs timing] disk_cache_hit=0");
                }
                let (bm25_index, raw_embeddings, chunks, graph, mined_cjk) = create_index_from_path(
                    &path,
                    &encoder,
                    extensions,
                    ignore,
                    content_scope,
                    &path,
                )?;
                if let Some(files) = stamp.clone() {
                    // Sidecar first: a JSON cache must never point at a
                    // missing or truncated embedding file. Rows are stored
                    // pre-normalized (unit length) so warm loads skip the
                    // per-row normalize pass entirely; normalization is
                    // idempotent, so incremental-refresh rows copied verbatim
                    // from a normalized index stay consistent.
                    let dim = raw_embeddings.ncols();
                    let count = raw_embeddings.nrows() * dim;
                    let flat: Vec<f32> = raw_embeddings.iter().copied().collect();
                    let _ = bm25_index.save_binary(&cache::bm25_sidecar_path(&cache_path));
                    if cache::save_embeddings_raw_flat(
                        &cache::embeddings_sidecar_path(&cache_path),
                        &flat,
                    )
                    .is_ok()
                    {
                        cache::write_meta(&cache_path, &path.display().to_string());
                        let payload = cache::CachedIndex {
                            version: cache::CACHE_VERSION,
                            model_id: encoder.model_id().to_string(),
                            root_path: path.display().to_string(),
                            content_scope: content_scope_tag(content_scope).to_string(),
                            files,
                            chunks: chunks.clone(),
                            embedding_count: count,
                            embedding_dim: dim,
                            cjk_expansion: mined_cjk.clone(),
                            graph: graph.clone(),
                        };
                        let _ = cache::save(&cache_path, &payload);
                    }
                }
                let semantic_index = SemanticIndex::new(raw_embeddings);
                (bm25_index, semantic_index, chunks, graph, mined_cjk, stamp.clone().unwrap_or_default())
            };

        let post_started = Instant::now();
        let file_sizes = file_sizes_from_stamps(&stamp_files, &path, &chunks);
        let t_sizes = post_started.elapsed().as_millis();
        let (file_mapping, language_mapping) = build_mappings(&chunks);
        if timing {
            eprintln!(
                "[semble_rs timing] post_load_sizes={}ms mappings={}ms",
                t_sizes,
                post_started.elapsed().as_millis()
            );
        }

        if timing {
            eprintln!(
                "[semble_rs timing] from_path_total={}ms",
                started.elapsed().as_millis()
            );
        }

        let path_stats = build_path_stats(&chunks);

        Ok(Self {
            encoder,
            bm25_index,
            semantic_index,
            chunks,
            root: Some(path),
            file_stamps: stamp_files,
            file_sizes,
            file_mapping,
            language_mapping,
            graph,
            cjk_expansion,
            path_stats,
        })
    }

    pub fn from_git(
        url: &str,
        ref_: Option<&str>,
        encoder: Option<StaticEncoder>,
        extensions: Option<&HashSet<String>>,
        ignore: Option<&HashSet<String>>,
        content_scope: crate::file_walker::ContentScope,
    ) -> Result<Self> {
        let tmp_dir = std::env::temp_dir().join(format!("semble-clone-{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir)?;

        let mut cmd = Command::new("git");
        cmd.args(["clone", "--depth", "1"]);
        if let Some(r) = ref_ {
            cmd.args(["--branch", r]);
        }
        cmd.args(["--", url, &tmp_dir.to_string_lossy()]);
        cmd.stdin(std::process::Stdio::null());
        cmd.stdout(std::process::Stdio::null());
        cmd.stderr(std::process::Stdio::piped());

        let output = cmd.output().map_err(|e| {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            anyhow::anyhow!("git is not installed or not on PATH: {e}")
        })?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let _ = std::fs::remove_dir_all(&tmp_dir);
            bail!("git clone failed for {url:?}:\n{}", stderr.trim());
        }

        let encoder = match encoder {
            Some(e) => e,
            None => StaticEncoder::load(None).context("Failed to load embedding model")?,
        };

        let resolved = tmp_dir.canonicalize().unwrap_or_else(|_| tmp_dir.clone());
        let result = create_index_from_path(
            &resolved,
            &encoder,
            extensions,
            ignore,
            content_scope,
            &resolved,
        );

        let (bm25_index, raw_embeddings, chunks, graph, cjk_expansion) = match result {
            Ok(r) => r,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&tmp_dir);
                return Err(e);
            }
        };
        let semantic_index = SemanticIndex::new(raw_embeddings);

        let file_sizes = compute_file_sizes(&resolved, &chunks);
        let (file_mapping, language_mapping) = build_mappings(&chunks);
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let path_stats = build_path_stats(&chunks);

        Ok(Self {
            encoder,
            bm25_index,
            semantic_index,
            chunks,
            root: None,
            file_stamps: Vec::new(),
            file_sizes,
            file_mapping,
            language_mapping,
            graph,
            cjk_expansion,
            path_stats,
        })
    }


    /// Expand a CJK query with Latin code tokens mined from the corpus:
    /// each query bigram that appears in the co-occurrence table contributes
    /// its strongest partner identifiers, appended to the query text so every
    /// downstream channel (BM25, semantic, path scoring) sees them.
    fn expand_cjk_query(&self, query: &str) -> String {
        if self.cjk_expansion.is_empty() || !query.chars().any(crate::tokens::is_cjk_char) {
            return query.to_string();
        }
        let lookup: std::collections::HashMap<&str, &[String]> = self
            .cjk_expansion
            .iter()
            .map(|(bg, partners)| (bg.as_str(), partners.as_slice()))
            .collect();
        let mut extra: Vec<String> = Vec::new();
        for bg in crate::tokens::cjk_bigrams_of(query) {
            if let Some(partners) = lookup.get(bg.as_str()) {
                for p in partners.iter().take(2) {
                    if !extra.contains(p) {
                        extra.push(p.clone());
                    }
                }
            }
            if extra.len() >= 6 {
                break;
            }
        }
        if extra.is_empty() {
            return query.to_string();
        }
        format!("{query} {}", extra.join(" "))
    }
    pub fn search(
        &self,
        query: &str,
        top_k: usize,
        alpha: Option<f64>,
        filter_languages: Option<&[String]>,
        filter_paths: Option<&[String]>,
    ) -> Vec<SearchResult> {
        if self.chunks.is_empty() || query.trim().is_empty() {
            return Vec::new();
        }
        let query = self.expand_cjk_query(query);
        // Query-side spelling correction against the live BM25 vocabulary
        // (natural-language queries only; see correct_spelling).
        let query = crate::search::correct_spelling(&query, &self.bm25_index);

        let selector = self.get_selector(filter_languages, filter_paths);
        let selector_ref = selector.as_deref();

        let results = search_hybrid(
            &query,
            &self.encoder,
            &self.semantic_index,
            &self.bm25_index,
            &self.chunks,
            top_k,
            alpha,
            selector_ref,
            Some(&self.graph),
            &self.file_mapping,
            &self.path_stats,
        );

        save_search_stats(&results, CallType::Search, &self.file_sizes);
        results
    }

    /// Resolve an exact name to the chunks that declare, call, implement or
    /// mention it. "Where is this defined" is a fact about the code, not a
    /// matter of degree - matches come back scored 1.0 in source order,
    /// mirroring upstream semble's `navigate`.
    /// Incremental refresh for agent sessions: re-index only files whose
    /// size or mtime changed since this index was built, keeping chunks and
    /// embedding rows for everything untouched. Persists the refreshed state
    /// so subsequent processes hit it directly. Returns the number of files
    /// re-processed (0 when nothing changed). Requires a local root.
    pub fn refresh_incremental(&mut self) -> anyhow::Result<usize> {
        let Some(root) = self.root.clone() else {
            anyhow::bail!("incremental refresh requires a local repository path");
        };
        if self.file_stamps.is_empty() {
            anyhow::bail!("no stamps captured at index time; refresh unavailable");
        }
        let new_stamp =
            crate::index::cache::source_stamp(&root, None, None, crate::file_walker::ContentScope::Code)
                .ok_or_else(|| anyhow::anyhow!("failed to capture file stamps"))?;
        let diff =
            crate::index::create::diff_file_stamps(&self.file_stamps, &new_stamp);
        let changed = diff.removed.len() + diff.modified.len() + diff.added.len();
        if changed == 0 {
            return Ok(0);
        }

        // Build a throwaway payload view from live state, run the shared
        // patcher, then adopt its outputs.
        let dim = self.semantic_index.rows().ncols();
        let mut scratch = crate::index::cache::CachedIndex {
            version: crate::index::cache::CACHE_VERSION,
            model_id: self.encoder.model_id().to_string(),
            root_path: root.display().to_string(),
            content_scope: "code".to_string(),
            files: std::mem::take(&mut self.file_stamps),
            chunks: std::mem::take(&mut self.chunks),
            embedding_count: self.semantic_index.rows().len() * dim,
            embedding_dim: dim,
            cjk_expansion: std::mem::take(&mut self.cjk_expansion),
            graph: std::mem::take(&mut self.graph),
        };
        let cache_dir = ::dirs::cache_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join("semble_rs");
        let temp_cache = cache_dir.join("index-refresh-tmp.json");
        let outcome = crate::index::create::apply_incremental_refresh(
            &root,
            &root,
            &temp_cache,
            &mut scratch,
            &new_stamp,
            &diff,
            &self.encoder,
            false,
        )?;

        // Adopt the refreshed state and persist it so later CLI invocations
        // hit the refreshed cache directly.
        let crate::index::create::RefreshSidecars {
            flat_embeddings: flat_for_persist,
            ..
        } = outcome;
        self.file_stamps = scratch.files;
        self.chunks = scratch.chunks;
        self.cjk_expansion = scratch.cjk_expansion;
        self.graph = scratch.graph;
        self.graph.rebuild_reverse_index();
        self.path_stats = build_path_stats(&self.chunks);
        self.bm25_index = crate::bm25::Bm25Index::build_streaming(self.chunks.len(), |i| {
            crate::tokens::tokenize(&create::enrich_for_bm25_for_cache(&self.chunks[i]))
        });
        let semantic = SemanticIndex::from_flat(flat_for_persist.clone(), dim)
            .map_err(|e| anyhow::anyhow!("refresh produced bad embeddings: {e}"))?;
        self.semantic_index = semantic;

        // Persist the refreshed payload + sidecars under the real cache key.
        let model_id = self.encoder.model_id().to_string();
        let scope_tag = "code";
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        use std::hash::{Hash, Hasher};
        root.to_string_lossy().hash(&mut hasher);
        model_id.hash(&mut hasher);
        scope_tag.hash(&mut hasher);
        let real_path = cache_dir.join(format!("index-{:016x}.json", hasher.finish()));
        let payload = crate::index::cache::CachedIndex {
            version: crate::index::cache::CACHE_VERSION,
            model_id,
            root_path: root.display().to_string(),
            content_scope: scope_tag.to_string(),
            files: new_stamp,
            chunks: self.chunks.clone(),
            embedding_count: self.semantic_index.rows().len() * dim,
            embedding_dim: dim,
            cjk_expansion: self.cjk_expansion.clone(),
            graph: self.graph.clone(),
        };
        cache::write_meta(&real_path, &root.display().to_string());
        cache::save(&real_path, &payload);
        let _ = cache::save_embeddings_raw_flat(
            &cache::embeddings_sidecar_path(&real_path),
            &flat_for_persist,
        );
        // Persist the in-memory BM25 index built during adoption above -
        // rebuilding the token vectors a second time here doubled peak RSS
        // on 200k+-chunk repos.
        let _ = self.bm25_index.save_binary(&cache::bm25_sidecar_path(&real_path));

        Ok(changed)
    }

    pub fn navigate(
        &self,
        symbol: &str,
        relation: &str,
        top_k: usize,
        filter_paths: Option<&[String]>,
    ) -> Vec<crate::types::SearchResult> {
        use crate::ranking::penalties::is_test_path;
        let name = symbol.trim();
        if name.is_empty() || self.chunks.is_empty() {
            return Vec::new();
        }
        let whole_word = |content: &str| -> bool {
            content.match_indices(name).any(|(pos, _)| {
                let bytes = content.as_bytes();
                let before_ok = pos == 0
                    || !(bytes[pos - 1].is_ascii_alphanumeric() || bytes[pos - 1] == b'_');
                let end = pos + name.len();
                let after_ok = end >= bytes.len()
                    || !(bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
                before_ok && after_ok
            })
        };
        let defining: HashSet<usize> = self
            .chunks
            .iter()
            .enumerate()
            .filter(|(_, c)| c.symbols.iter().any(|s| s == name))
            .map(|(i, _)| i)
            .collect();
        let in_scope = |idx: usize| -> bool {
            match filter_paths {
                Some(paths) => paths.iter().any(|p| {
                    let fp = &self.chunks[idx].file_path;
                    fp == p || fp.starts_with(&format!("{p}/"))
                }),
                None => true,
            }
        };
        // References/tests scan every chunk's content for a whole-word match;
        // the BM25 postings narrow the candidate set first so the O(total
        // content) scan only touches chunks that actually contain the token.
        let lexical_candidates: Option<std::collections::HashSet<usize>> =
            if matches!(relation, "references" | "tests") {
                Some(self.bm25_index.documents_with(&name.to_lowercase()).into_iter().collect())
            } else {
                None
            };
        let mut matched: Vec<usize> = self
            .chunks
            .iter()
            .enumerate()
            .filter(|(idx, chunk)| {
                if !in_scope(*idx) {
                    return false;
                }
                match relation {
                    "definition" => chunk.symbols.iter().any(|s| s == name),
                    "callers" => chunk.calls.iter().any(|c| c == name),
                    "implementations" => chunk.bases.iter().any(|b| b == name),
                    "tests" => !defining.contains(idx)
                        && lexical_candidates
                            .as_ref()
                            .is_some_and(|set| set.contains(idx))
                        && whole_word(&chunk.content)
                        && is_test_path(&chunk.file_path),
                    _ => {
                        !defining.contains(idx)
                            && lexical_candidates
                                .as_ref()
                                .is_some_and(|set| set.contains(idx))
                            && whole_word(&chunk.content)
                    }
                }
            })
            .map(|(idx, _)| idx)
            .collect();
        matched.sort_by_key(|&idx| {
            let c = &self.chunks[idx];
            (c.file_path.clone(), c.start_line)
        });
        matched
            .into_iter()
            .take(top_k.max(1))
            .map(|idx| crate::types::SearchResult {
                chunk: self.chunks[idx].clone(),
                score: 1.0,
                match_lines: Vec::new(),
            })
            .collect()
    }

    pub fn find_related(&self, source: &Chunk, top_k: usize) -> Vec<SearchResult> {
        let selector = source
            .language
            .as_ref()
            .and_then(|lang| self.language_mapping.get(lang))
            .map(|indices| indices.as_slice());

        let query_embedding = match self.encoder.encode_single(&source.content) {
            Ok(e) => e,
            Err(_) => return Vec::new(),
        };

        let results = self
            .semantic_index
            .query(&query_embedding, top_k + 1, selector);
        let results: Vec<SearchResult> = results
            .into_iter()
            .filter(|&(idx, _)| self.chunks[idx] != *source)
            .take(top_k)
            .map(|(idx, dist)| SearchResult {
                chunk: self.chunks[idx].clone(),
                score: (1.0 - dist) as f64,
                match_lines: vec![],
            })
            .collect();

        save_search_stats(&results, CallType::FindRelated, &self.file_sizes);
        results
    }

    pub fn stats(&self) -> IndexStats {
        let mut language_counts: HashMap<String, usize> = HashMap::new();
        for chunk in &self.chunks {
            if let Some(lang) = &chunk.language {
                *language_counts.entry(lang.clone()).or_default() += 1;
            }
        }
        IndexStats {
            indexed_files: self.file_mapping.len(),
            total_chunks: self.chunks.len(),
            languages: language_counts,
        }
    }

    pub fn chunks(&self) -> &[Chunk] {
        &self.chunks
    }
    pub fn graph(&self) -> &DependencyGraph {
        &self.graph
    }

    fn get_selector(
        &self,
        filter_languages: Option<&[String]>,
        filter_paths: Option<&[String]>,
    ) -> Option<Vec<usize>> {
        let mut indices = Vec::new();
        if let Some(langs) = filter_languages {
            for lang in langs {
                if let Some(ids) = self.language_mapping.get(lang) {
                    indices.extend(ids);
                }
            }
        }
        if let Some(paths) = filter_paths {
            for path in paths {
                if let Some(ids) = self.file_mapping.get(path) {
                    indices.extend(ids);
                }
            }
        }
        if indices.is_empty() {
            None
        } else {
            indices.sort();
            indices.dedup();
            Some(indices)
        }
    }
}

fn compute_file_sizes(root: &Path, chunks: &[Chunk]) -> HashMap<String, usize> {
    let mut sizes: HashMap<String, usize> = HashMap::new();
    for chunk in chunks {
        if sizes.contains_key(&chunk.file_path) {
            continue;
        }
        if let Ok(content) = std::fs::read_to_string(root.join(&chunk.file_path)) {
            sizes.insert(chunk.file_path.clone(), content.len());
        }
    }
    sizes
}

/// File byte sizes from the already-loaded source stamps (zero I/O), falling
/// back to a read only for paths missing from the stamp set. The previous
/// implementation re-read every file's full content on EVERY warm query,
/// which dominated cache-hit latency (273ms of 452ms on a 20k-file corpus).
fn file_sizes_from_stamps(
    stamps: &[crate::index::cache::FileStamp],
    root: &Path,
    chunks: &[Chunk],
) -> HashMap<String, usize> {
    let mut sizes: HashMap<String, usize> = HashMap::with_capacity(stamps.len());
    for stamp in stamps {
        sizes.insert(stamp.relative_path.clone(), stamp.size as usize);
    }
    for chunk in chunks {
        if !sizes.contains_key(&chunk.file_path) {
            if let Ok(content) = std::fs::read_to_string(root.join(&chunk.file_path)) {
                sizes.insert(chunk.file_path.clone(), content.len());
            }
        }
    }
    sizes
}

fn build_mappings(chunks: &[Chunk]) -> (HashMap<String, Vec<usize>>, HashMap<String, Vec<usize>>) {
    let mut file_mapping: HashMap<String, Vec<usize>> = HashMap::new();
    let mut language_mapping: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, chunk) in chunks.iter().enumerate() {
        file_mapping
            .entry(chunk.file_path.clone())
            .or_default()
            .push(i);
        if let Some(lang) = &chunk.language {
            language_mapping.entry(lang.clone()).or_default().push(i);
        }
    }
    (file_mapping, language_mapping)
}
