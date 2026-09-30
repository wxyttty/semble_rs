mod cache;
pub(crate) use cache::cache_dir;
pub mod create;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

use crate::bm25::Bm25Index;
use crate::encoder::{SemanticIndex, StaticEncoder};
use crate::graph::DependencyGraph;
use crate::ranking::paths::{build_path_semantic_index, build_path_stats, PathSemanticIndex, PathStats};
use crate::search::search_hybrid;
use crate::stats::save_search_stats;
use crate::types::{CallType, Chunk, Freshness, IndexStats, SearchResult, SkippedFiles};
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
    /// Per-file embeddings of expanded path documents: the semantic half of
    /// path recall (see `PathSemanticIndex`).
    path_semantic: PathSemanticIndex,
    /// Whether this index was verified against the working tree when it was
    /// loaded. Warm MCP entries can be older than that; see `freshness()`.
    freshness: Freshness,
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
            eprintln!(
                "[semble_rs timing] orphan_sweep={}ms",
                t_cleanup.elapsed().as_millis()
            );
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

        let cache_path =
            cache::cache_path(&path, encoder.model_id(), content_scope_tag(content_scope));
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
                eprintln!(
                    "[semble_rs timing] cache_load_1={}ms",
                    first_load_started.elapsed().as_millis()
                );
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
                    first_load.as_ref().is_some_and(|p| p.files != *new_stamp)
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
                let mut diff = create::diff_file_stamps(&stale_payload.files, new_stamp);
                // Metadata-dirty files get one content check before any
                // re-parse work: a checkout/rsync touches every mtime while
                // leaving bytes identical, which used to downgrade a
                // no-op refresh into a full re-encode. Legacy stamps without
                // a stored hash get backfilled here (they stay dirty for
                // this round only).
                let backfill =
                    cache::verify_dirty_by_content(&path, &stale_payload.files, &mut diff);
                for (rel, hash) in &backfill {
                    if let Some(stamp) = stale_payload
                        .files
                        .iter_mut()
                        .find(|s| &s.relative_path == rel)
                    {
                        stamp.content_hash = Some(*hash);
                    }
                }
                let verified_changes = diff.removed.len() + diff.modified.len() + diff.added.len();
                if verified_changes == 0 {
                    if timing {
                        eprintln!(
                            "[semble_rs timing] content_verify_absorbed_all_mtime_noise={}ms files={}",
                            refresh_started.elapsed().as_millis(),
                            backfill.len()
                        );
                    }
                    // Stamps still differ from the old payload's (mtimes
                    // changed) - persist the refreshed stamps so future
                    // runs don't re-verify the same noise.
                    stale_payload.files = new_stamp.clone();
                    let _ = cache::save(&cache_path, &stale_payload);
                    refreshed = Some(stale_payload);
                } else {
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
                            let _ = cache::save(&cache_path, &stale_payload);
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
            let pathdoc_path = cache::pathdocs_sidecar_path(&cache_path);
            let (count, dim) = (payload.embedding_count, payload.embedding_dim);
            let loaded_bm25 = std::thread::scope(|scope| {
                let h_bm25 = scope.spawn(|| Bm25Index::load_binary(&bm25_path));
                h_bm25.join().unwrap_or(None)
            });
            // Self-describing (n + dim header), read after the payload so a
            // mismatched/stale sidecar can be rebuilt from chunks below.
            let loaded_pathdocs = PathSemanticIndex::load_sidecar(&pathdoc_path);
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
                SemanticIndex::from_mmap_quantized_or_f32(&emb_path, count, dim).ok()?
            } else {
                SemanticIndex::from_flat(Vec::new(), 0).ok()?
            };
            let graph_started = Instant::now();
            let mut graph = payload.graph;
            graph.rebuild_reverse_index();
            if timing {
                eprintln!(
                    "[semble_rs timing] graph_rebuild={}ms",
                    graph_started.elapsed().as_millis()
                );
            }
            let expansion = std::mem::take(&mut payload.cjk_expansion);
            Some((
                payload.chunks,
                semantic_index,
                graph,
                loaded_bm25,
                expansion,
                payload.files.clone(),
                loaded_pathdocs,
            ))
        });

        let (
            bm25_index,
            semantic_index,
            chunks,
            graph,
            cjk_expansion,
            stamp_files,
            warm_pathdocs,
        ) = if let Some((chunks, semantic_index, graph, loaded_bm25, expansion, stamp_files, warm_pathdocs)) =
            cached
        {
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
                (
                    bm25_index,
                    semantic_index,
                    chunks,
                    graph,
                    expansion,
                    stamp_files,
                    warm_pathdocs,
                )
            } else {
                if timing {
                    eprintln!("[semble_rs timing] disk_cache_hit=0");
                }
                let (bm25_index, raw_embeddings, chunks, graph, mined_cjk) =
                    create_index_from_path(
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
                        // Quantized copy alongside f32 (opt-in read path); f32
                        // stays authoritative, so a failed i8 write is benign.
                        if std::env::var_os("SEMBLE_QUANT").is_none_or(|v| v != "off") {
                            let _ = cache::save_embeddings_i8(
                                &cache::embeddings_sidecar_path(&cache_path),
                                &flat,
                                count,
                                dim,
                            );
                        }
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
                            embed_input_ver: cache::embed_input_version(),
                            cjk_expansion: mined_cjk.clone(),
                            graph: graph.clone(),
                        };
                        let _ = cache::save(&cache_path, &payload);
                    }
                }
                // Cold builds serve the same representation warm loads do:
                // with the quantized read path on (default), reload through
                // the warm constructor so a cache's first and later calls
                // return identical rankings (measured: f32 cold vs i8 warm
                // flipped borderline queries — the eval harness read it as
                // run-to-run nondeterminism).
                let semantic_index = if std::env::var_os("SEMBLE_QUANT")
                    .is_none_or(|v| v != "off")
                {
                    let dim = raw_embeddings.ncols();
                    let count = raw_embeddings.nrows() * dim;
                    let emb_sidecar = cache::embeddings_sidecar_path(&cache_path);
                    SemanticIndex::from_mmap_quantized_or_f32(&emb_sidecar, count, dim)
                        .unwrap_or_else(|_| SemanticIndex::new(raw_embeddings))
                } else {
                    SemanticIndex::new(raw_embeddings)
                };
                (
                    bm25_index,
                    semantic_index,
                    chunks,
                    graph,
                    mined_cjk,
                    stamp.clone().unwrap_or_default(),
                    None,
                )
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
        // Warm runs reuse the persisted vectors; cold runs (or a missing/
        // unreadable sidecar) encode one path document per unique file.
        let path_semantic = match warm_pathdocs {
            Some(idx) => idx,
            None => {
                let built = build_path_semantic_index(&chunks, &encoder);
                let _ = built.save_sidecar(&cache::pathdocs_sidecar_path(&cache_path));
                built
            }
        };

        // The stamp walk is what makes a claim about the tree verifiable: no
        // stamp list means no later check can prove the index is current.
        let freshness = if stamp.is_some() {
            Freshness::Fresh
        } else {
            Freshness::Unverified
        };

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
            path_semantic,
            freshness,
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
        // The cache key is the logical source, not the clone path: a
        // pid-based temp dir would make every process build a fresh cache
        // entry and git-URL searches would never hit warm loads.
        let source_key = cache::git_source_key(url, ref_);
        let clone = cache::clone_dir(&source_key);
        cache::refresh_shallow_clone(url, ref_, &clone)
            .map_err(|e| anyhow::anyhow!("git clone/refresh failed for {url:?}: {e}"))?;
        cache::mark_clone_live(&clone);

        let encoder = match encoder {
            Some(e) => e,
            None => StaticEncoder::load(None).context("Failed to load embedding model")?,
        };

        let resolved = clone.canonicalize().unwrap_or_else(|_| clone.clone());
        // The clone root IS the cache root: the whole from_path warm/
        // incremental machinery (content-hash dirty check included) applies
        // unchanged. A re-clone that only bumped mtimes degrades to a
        // no-op verify; changed files re-encode individually.
        Self::from_path(&resolved, Some(encoder), extensions, ignore, content_scope)
    }

    /// Expand a CJK query with Latin code tokens mined from the corpus:
    /// each query bigram that appears in the co-occurrence table contributes
    /// its strongest partner identifiers, appended to the query text so every
    /// downstream channel (BM25, semantic, path scoring) sees them.
    /// Returns (expanded query, projection query). The expanded text keeps
    /// corpus-mined Latin tokens glued to the CJK query for BM25; the
    /// projection is those tokens alone. Mean-pooled embeddings dilute
    /// tail-appended tokens inside a long CJK query, so the projection is
    /// issued as its own facet (rank-vote fusion) where an all-English
    /// vector can align with English identifiers and path documents.
    fn expand_cjk_query(&self, query: &str) -> (String, Option<String>) {
        if self.cjk_expansion.is_empty() || !query.chars().any(crate::tokens::is_cjk_char) {
            return (query.to_string(), None);
        }
        let lookup: std::collections::HashMap<&str, &[String]> = self
            .cjk_expansion
            .iter()
            .map(|(bg, partners)| (bg.as_str(), partners.as_slice()))
            .collect();
        // Partner specificity within the query: a partner mined under ONE
        // query bigram ("tray" ← 托盘) is domain vocabulary; a partner shared
        // by many query bigrams ("claude" ← 系统/实现/处理 wallpaper) is the
        // app's ambient vocabulary. In bigram order the wallpaper filled the
        // slot cap before the specific bigram was ever visited (measured:
        // "系统托盘…" projected to switch/claude/code/app, tray.rs unreachable),
        // so partners are ordered by how few query bigrams sourced them,
        // discovery order kept inside each group.
        let query_bigrams = crate::tokens::cjk_bigrams_of(query);
        let mut partner_meta: Vec<(String, usize, usize)> = Vec::new(); // (partner, sources, discovery)
        let mut seen: HashMap<String, usize> = HashMap::new();
        let mut discovery = 0usize;
        for bg in &query_bigrams {
            if let Some(partners) = lookup.get(bg.as_str()) {
                for p in partners.iter().take(2) {
                    let entry = seen.entry((*p).clone()).or_insert_with(|| {
                        partner_meta.push(((*p).clone(), 0, discovery));
                        discovery += 1;
                        0
                    });
                    *entry += 1;
                }
            }
        }
        for (partner, sources, _) in &mut partner_meta {
            *sources = seen[partner];
        }
        partner_meta.sort_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| a.2.cmp(&b.2))
        });
        let extra: Vec<String> = partner_meta
            .into_iter()
            .map(|(p, _, _)| p)
            .take(8)
            .collect();
        if std::env::var_os("SEMBLE_DEBUG_CJK").is_some() {
            for bg in &query_bigrams {
                if let Some(partners) = lookup.get(bg.as_str()) {
                    eprintln!("[cjk] bigram={bg:?} partners={partners:?}");
                }
            }
            eprintln!("[cjk] query={query:?} projection={extra:?}");
        }
        if extra.is_empty() {
            return (query.to_string(), None);
        }
        let projection = extra.join(" ");
        // Facet-only: the projection rides as its own query angle (RRF-voted),
        // never appended to the primary query. Appending made partner
        // identifiers first-class evidence for the identifier/path channels,
        // so one wrong partner hijacked the ranking (measured: rare partner
        // fragments lifted random files to top-1); as a facet its influence is
        // bounded by rank votes and the primary query keeps exact evidence.
        (query.to_string(), Some(projection))
    }
    pub fn search(
        &self,
        query: &str,
        top_k: usize,
        alpha: Option<f64>,
        scope: Option<&crate::scope::QueryScope>,
    ) -> crate::types::SearchOutput {
        if self.chunks.is_empty() || query.trim().is_empty() {
            return crate::types::SearchOutput::default();
        }
        // A scope that matched nothing stays empty: collapsing it to `None`
        // would silently answer a question about files the caller excluded.
        let selector = match scope.filter(|s| !s.is_empty()) {
            Some(scope) => {
                let ids: Vec<usize> = self
                    .chunks
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| scope.matches_chunk(c))
                    .map(|(i, _)| i)
                    .collect();
                if ids.is_empty() {
                    return crate::types::SearchOutput::default();
                }
                Some(ids)
            }
            None => None,
        };
        let (query, cjk_projection) = self.expand_cjk_query(&query);
        // Query-side spelling correction against the live BM25 vocabulary
        // (natural-language queries only; see correct_spelling).
        let query = crate::search::correct_spelling(&query, &self.bm25_index);

        let selector_ref = selector.as_deref();

        // Multi-clause queries run once per facet and fuse by rank votes
        // (OCE planner parity): the full query keeps its own pass, each
        // sentence/sub-clause adds an independent angle so a facet like
        // `catalogNo` can reach the mapper XML the pooled query misses.
        let facets = crate::search::split_query_facets(&query);
        // The CJK projection rides as one more facet: an all-English query
        // that can actually align with identifiers and path documents.
        let mut facets = facets;
        // The projection obeys the same master switch as other facets, and
        // symbol-anchored queries never take it: additive queries only
        // dilute exact lexical evidence. is_symbol_query's identifier
        // regexes miss mixed CJK queries ("\`auth_start_login\` 的完整调用
        // 链…"), so a literal backtick check guards that case too (measured:
        // cc-switch Q42 top1 flipped until this guard).
        let facets_enabled = std::env::var("SEMBLE_FACETS").ok().as_deref() != Some("off");
        // The mined CJK projection rides as an additive-bonus variant inside
        // the primary pass instead of its own facet group: facet RRF votes key
        // on chunk location, so a facet ranking a different span of an
        // already-ranked file split its vote against the main query instead
        // of reinforcing it (measured: tray.rs #1 in the projection facet
        // stayed #4 fused). The guards keep locator/symbol queries on exact
        // lexical evidence.
        let projection = cjk_projection.filter(|_| {
            facets_enabled
                && !query.contains('`')
                && !crate::ranking::boosting::is_symbol_query(&query)
        });
        let results = if facets.len() > 1 {
            let mut weak_match = false;
            let mut broad = false;
            let mut emitted = top_k;
            let groups: Vec<Vec<SearchResult>> = facets
                .iter()
                .enumerate()
                .map(|(facet_no, facet)| {
                    let outcome = search_hybrid(
                        facet,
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
                        Some(&self.path_semantic),
                        // The projection describes the full query; attach it
                        // to facet 0 only.
                        projection.as_deref().filter(|_| facet_no == 0),
                    );
                    // The full query is facet 0; only its head-weakness verdict
                    // counts — a short facet clause scoring low proves nothing.
                    if facet_no == 0 {
                        weak_match = outcome.weak_match;
                    }
                    broad |= outcome.broad;
                    emitted = emitted.max(outcome.emitted);
                    outcome.results
                })
                .collect();
            // Fuse at pool depth; the emitted-window cut happens after merge.
            let fused = crate::search::fuse_groups(&groups, emitted.max(1) + 8);
            (fused, weak_match, broad, emitted)
        } else {
            let outcome = search_hybrid(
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
                Some(&self.path_semantic),
                projection.as_deref(),
            );
            (outcome.results, outcome.weak_match, outcome.broad, outcome.emitted)
        };
        let (mut results, weak_match, broad, emitted) = results;

        // Adjacent spans of one file merge and tiny spans get padded from the
        // real file (unreadable files keep their original spans untouched).
        // Merging runs BEFORE the emitted-window cut: fused spans free slots
        // that backfill from the next-best ranked entries — truncating first
        // would shrink the window instead and let tail expansions leak into
        // it (measured: call-chain heads pushed out of top-10).
        let root = self.root.clone();
        let mut results = crate::search::merge_and_pad_spans(results, |rel_path| {
            let root = root.as_ref()?;
            let raw = std::fs::read_to_string(root.join(rel_path)).ok()?;
            Some(
                raw.lines()
                    .map(|line| line.strip_suffix('\r').unwrap_or(line).to_string())
                    .collect(),
            )
        });
        results.truncate(emitted.max(1));
        // One-hop structural expansion rides at the tail, beyond the emitted
        // window, where budget consumers can drop it freely.
        crate::search::expand_relations(&mut results, &self.chunks, selector.as_deref());
        let related_symbols = crate::search::related_symbol_hints(&results, &self.chunks);
        // IDF-weighted query coverage over the emitted head (expansion tail
        // excluded — it is not a query match). The abstention signal a
        // confidence score cannot provide: how much of the question do
        // these results actually explain.
        let coverage = crate::search::query_coverage(
            &query,
            &results,
            &self.bm25_index,
            3,
        );

        save_search_stats(&results, CallType::Search, &self.file_sizes);
        crate::types::SearchOutput {
            results,
            related_symbols,
            weak_match,
            broad,
            coverage,
        }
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
        let new_stamp = crate::index::cache::source_stamp(
            &root,
            None,
            None,
            crate::file_walker::ContentScope::Code,
        )
        .ok_or_else(|| anyhow::anyhow!("failed to capture file stamps"))?;
        let mut diff = crate::index::create::diff_file_stamps(&self.file_stamps, &new_stamp);
        // Content-verify metadata-dirty files before re-encoding: mtime-only
        // touches (checkout/touch) absorb here instead of downgrading to a
        // full refresh. Legacy stamps backfill their hash and stay dirty for
        // this one round.
        let backfill =
            crate::index::cache::verify_dirty_by_content(&root, &self.file_stamps, &mut diff);
        for (rel, hash) in &backfill {
            if let Some(stamp) = self
                .file_stamps
                .iter_mut()
                .find(|s| &s.relative_path == rel)
            {
                stamp.content_hash = Some(*hash);
            }
        }
        let changed = diff.removed.len() + diff.modified.len() + diff.added.len();
        if changed == 0 {
            // Keep the backfilled/refreshed stamps so the next refresh
            // compares against current mtimes instead of re-verifying noise.
            self.file_stamps = new_stamp;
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
            embed_input_ver: crate::index::cache::embed_input_version(),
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
            embed_input_ver: crate::index::cache::embed_input_version(),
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
        let _ = self
            .bm25_index
            .save_binary(&cache::bm25_sidecar_path(&real_path));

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
                let before_ok =
                    pos == 0 || !(bytes[pos - 1].is_ascii_alphanumeric() || bytes[pos - 1] == b'_');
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
                Some(
                    self.bm25_index
                        .documents_with(&name.to_lowercase())
                        .into_iter()
                        .collect(),
                )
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
                    "tests" => {
                        !defining.contains(idx)
                            && lexical_candidates
                                .as_ref()
                                .is_some_and(|set| set.contains(idx))
                            && whole_word(&chunk.content)
                            && is_test_path(&chunk.file_path)
                    }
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
                channels: None,
                expansion: false,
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
                channels: Some("vector".to_string()),
                expansion: false,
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

    /// BM25 index accessor for query-side scoring (coverage, spell check).
    pub fn bm25(&self) -> &Bm25Index {
        &self.bm25_index
    }

    pub fn chunks(&self) -> &[Chunk] {
        &self.chunks
    }

    /// Trust state of this index with respect to the working tree, as decided
    /// when it was loaded. MCP may downgrade it for a throttled warm hit.
    pub fn freshness(&self) -> Freshness {
        self.freshness
    }

    /// Files the walker admitted but the indexer refused to read because of
    /// the size cap. Derived from the file stamps - every admitted file has a
    /// stamp whether or not it produced chunks - so it costs no extra IO, just
    /// one pass. Lazy: callers only pay for it when a header is rendered.
    pub fn skipped_files(&self) -> SkippedFiles {
        skipped_from_stamps(&self.file_stamps)
    }

    /// Files and chunks a scope would let through, for the output footer that
    /// explains an empty result set. Separate from `search`'s own pass so the
    /// unscoped path pays nothing.
    pub fn scope_summary(&self, scope: &crate::scope::QueryScope) -> (usize, usize) {
        let mut files: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut chunks = 0usize;
        for chunk in &self.chunks {
            if scope.matches_chunk(chunk) {
                chunks += 1;
                files.insert(&chunk.file_path);
            }
        }
        (files.len(), chunks)
    }

    /// Read the source around a chunk's line range, expanding `context_lines`
    /// above/below for agent UI. `...` marks the truncation point. Returns
    /// `None` when the index has no local root (git-scoped sessions) or the
    /// file is unreadable.
    pub fn read_snippet_context(
        &self,
        rel_path: &str,
        start_line: usize,
        end_line: usize,
        context_lines: usize,
    ) -> Option<String> {
        let root = self.root.as_ref()?;
        let path = root.join(rel_path);
        let raw = std::fs::read_to_string(&path).ok()?;
        let file_lines: Vec<&str> = raw
            .lines()
            .map(|line| line.strip_suffix('\r').unwrap_or(line))
            .collect();
        let total = file_lines.len();
        if start_line == 0 || end_line < start_line {
            return Some(String::new());
        }
        let chunk_start = (start_line - 1).min(total);
        let chunk_end = end_line.min(total);
        let above_start = chunk_start.saturating_sub(context_lines);
        let below_end = chunk_end.saturating_add(context_lines).min(total);

        let mut out: Vec<&str> = Vec::new();
        if above_start < chunk_start {
            out.extend_from_slice(&file_lines[above_start..chunk_start]);
            out.push("...");
        }
        if chunk_start < chunk_end {
            out.extend_from_slice(&file_lines[chunk_start..chunk_end]);
        }
        if chunk_end < below_end {
            out.push("...");
            out.extend_from_slice(&file_lines[chunk_end..below_end]);
        }
        Some(out.join("\n"))
    }

    pub fn graph(&self) -> &DependencyGraph {
        &self.graph
    }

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

/// See `SembleIndex::skipped_files`. Split out so `index_status` can report
/// the same number straight from a cached payload's stamps.
pub(crate) fn skipped_from_stamps(stamps: &[cache::FileStamp]) -> SkippedFiles {
    let mut out = SkippedFiles::default();
    for stamp in stamps {
        let cap = crate::file_walker::max_bytes_for_rel_path(&stamp.relative_path);
        if stamp.size > cap {
            out.count += 1;
            out.max_bytes = out.max_bytes.max(stamp.size);
        }
    }
    out
}

/// Read-only index health for one repository root (zg-style `status`).
/// Finds cached payloads whose meta records this root, diffs their file
/// stamps against the current tree (metadata level, no content re-verify),
/// and reports coverage plus staleness. Never builds or mutates anything.
///
/// Returns whether the root is *ready*: at least one cached index exists for it
/// and that index shows no drift against the current tree. Callers turn the
/// flag into a script gate (`status --check-ready` exits non-zero) without
/// having to parse the human-readable report.
pub fn index_status(root: &str, json: bool) -> anyhow::Result<bool> {
    use crate::index::cache::{cache_dir, load, source_stamp};

    let root_canon = std::path::Path::new(root)
        .canonicalize()
        .unwrap_or_else(|_| std::path::Path::new(root).to_path_buf());
    let root_str = root_canon.to_string_lossy().into_owned();

    let dir = cache_dir();
    let mut entries: Vec<(std::path::PathBuf, cache::CachedIndex)> = Vec::new();
    if dir.exists() {
        for entry in std::fs::read_dir(&dir)?.filter_map(|e| e.ok()) {
            let p = entry.path();
            if p.extension().is_some_and(|x| x == "bin") {
                let meta = p.with_extension("meta.json");
                if let Ok(bytes) = std::fs::read(&meta) {
                    if let Ok(m) = serde_json::from_slice::<cache::CacheEntryMeta>(&bytes) {
                        if m.root == root_str || m.root == root {
                            if let Some(payload) = load(&p) {
                                entries.push((p, payload));
                            }
                        }
                    }
                }
            }
        }
    }
    // newest payload first
    entries.sort_by_key(|(p, _)| {
        std::cmp::Reverse(
            std::fs::metadata(p)
                .and_then(|m| m.modified())
                .ok()
                .map(|t| t.elapsed().map(|e| e.as_secs()).unwrap_or(0))
                .unwrap_or(0),
        )
    });

    if !json {
        if entries.is_empty() {
            println!("no index cache found for {root_str}");
            return Ok(false);
        }
        println!("root: {root_str}");
    }
    let mut ready = false;
    let mut report: Vec<serde_json::Value> = Vec::new();
    for (p, payload) in &entries {
        // Diff against the current tree at metadata level. The scope string
        // round-trips through content_scope_tag's vocabulary.
        let scope = match payload.content_scope.as_str() {
            "code" => crate::file_walker::ContentScope::Code,
            "docs" => crate::file_walker::ContentScope::Docs,
            _ => crate::file_walker::ContentScope::All,
        };
        let current = source_stamp(&root_canon, None, None, scope)
            .unwrap_or_default();
        let diff = crate::index::create::diff_file_stamps(&payload.files, &current);
        let stale = diff.added.len() + diff.modified.len() + diff.removed.len();
        ready |= stale == 0;
        let skipped = skipped_from_stamps(&payload.files);
        let age_days = std::fs::metadata(p)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .map(|e| e.as_secs() / 86400)
            .unwrap_or(0);
        if json {
            report.push(serde_json::json!({
                "cache_file": p.display().to_string(),
                "model_id": payload.model_id,
                "content_scope": payload.content_scope,
                "indexed_files": payload.files.len(),
                "total_chunks": payload.chunks.len(),
                "embedding_dim": payload.embedding_dim,
                "age_days": age_days,
                "fresh": stale == 0,
                // Coverage the index itself cannot see: admitted, then refused.
                "skipped_oversized": skipped.count,
                "skipped_max_bytes": skipped.max_bytes,
                "stale": {
                    "added": diff.added.len(),
                    "modified": diff.modified.len(),
                    "removed": diff.removed.len(),
                    "total": stale,
                },
            }));
        } else {
            println!(
                "  model={} scope={} files={} chunks={} dim={} age={}d{}{}",
                payload.model_id,
                payload.content_scope,
                payload.files.len(),
                payload.chunks.len(),
                payload.embedding_dim,
                age_days,
                if skipped.is_empty() {
                    String::new()
                } else {
                    format!("  skipped={}", skipped.count)
                },
                if stale == 0 {
                    "  ✓ fresh".to_string()
                } else {
                    format!(
                        "  ⚠ stale: +{} ~{} -{} (run semble search to refresh)",
                        diff.added.len(),
                        diff.modified.len(),
                        diff.removed.len()
                    )
                }
            );
        }
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "root": root_str,
                "ready": ready,
                "indexes": report,
            }))
            .unwrap_or_else(|_| "{}".to_string())
        );
    }
    Ok(ready)
}

#[cfg(test)]
mod tests {
    use super::skipped_from_stamps;
    use crate::file_walker::{MAX_PROSE_BYTES, MAX_SOURCE_BYTES};
    use crate::index::cache::FileStamp;

    fn stamp(path: &str, size: u64) -> FileStamp {
        FileStamp {
            relative_path: path.into(),
            size,
            modified_nanos: 0,
            content_hash: None,
        }
    }

    #[test]
    fn coverage_counts_only_refused_files() {
        // A 2 MiB CHANGELOG now fits under the prose cap; a 2 MiB config does
        // not, so only the latter is a coverage gap.
        let skipped = skipped_from_stamps(&[
            stamp("docs/CHANGELOG.md", MAX_PROSE_BYTES - 1),
            stamp("config/data.json", MAX_SOURCE_BYTES + 1),
            stamp("src/main.rs", MAX_SOURCE_BYTES + 1),
            stamp("src/lib.rs", 10),
        ]);
        assert_eq!(skipped.count, 2);
        assert_eq!(skipped.max_bytes, MAX_SOURCE_BYTES + 1);
        assert!(!skipped.is_empty());
    }

    #[test]
    fn full_prose_example_stays_in_the_gap() {
        let skipped = skipped_from_stamps(&[stamp("big.md", MAX_PROSE_BYTES + 1)]);
        assert_eq!(skipped.count, 1);
        assert_eq!(skipped.max_bytes, MAX_PROSE_BYTES + 1);
    }

    #[test]
    fn clean_tree_reports_no_gap() {
        assert!(skipped_from_stamps(&[stamp("src/main.rs", 100)]).is_empty());
        assert!(skipped_from_stamps(&[]).is_empty());
    }
}
