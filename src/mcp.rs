//! Minimal MCP stdio server for agent integrations.
//!
//! The server keeps indexes alive for the lifetime of the process. This is
//! important for MCP clients, which issue many searches over one session.

use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result};
use serde_json::{json, Value};

use crate::encoder::StaticEncoder;
use crate::index::SembleIndex;
use crate::telemetry::{record_feedback, record_search, record_touch};
use crate::utils::{file_chunk_ranges, is_git_url, resolve_chunk_detailed};

struct ServerState {
    indexes: HashMap<String, CacheEntry>,
    /// Recency order for LRU eviction (see evict_lru).
    lru: std::collections::VecDeque<String>,
    model: Option<String>,
    /// Implicit-root fallback: literal `--path` or the process cwd, captured
    /// once at startup so a chdir later cannot silently retarget searches.
    default_root: String,
    content_scope: crate::file_walker::ContentScope,
    /// Encoder staged by the startup prewarm thread; taken by the first index
    /// build so the first tool call does not pay the model-load latency.
    prewarmed: std::sync::Arc<std::sync::Mutex<Option<crate::encoder::StaticEncoder>>>,
    prewarm_done: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Index built at startup for the implicit root (see `--path`), waiting to
    /// be adopted by the first matching `index_with` call. Tuple is
    /// (cache_key, index, stamp) so the slot only serves the exact
    /// (repo, content_scope) it was built for.
    prewarmed_index: std::sync::Arc<
        std::sync::Mutex<Option<(String, SembleIndex, Option<RepoStamp>)>>,
    >,
    /// Server-wide reranker policy ("off"|"auto"|"on"); a per-call `rerank`
    /// argument overrides it for that search only.
    rerank_mode: String,
}

struct CacheEntry {
    index: SembleIndex,
    stamp: Option<RepoStamp>,
    /// Throttle window for the per-call stamp validation (see index()):
    /// stat-ing every indexed file on EVERY tool call costs ~2 syscalls per
    /// file (16k files = 32k stats per query on openclaw-scale repos).
    last_stamp_check: Option<std::time::Instant>,
}

#[derive(Clone, PartialEq, Eq)]
struct RepoStamp {
    files: Vec<(PathBuf, u64, u128)>,
    directories: Vec<(PathBuf, u128)>,
}

fn modified_nanos(path: &Path) -> Option<u128> {
    path.metadata()
        .ok()?
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|duration| duration.as_nanos())
}

impl RepoStamp {
    fn capture(root: &Path, index: &SembleIndex) -> Option<Self> {
        let root = root.canonicalize().ok()?;
        let mut paths: Vec<PathBuf> = index
            .chunks()
            .iter()
            .map(|chunk| root.join(&chunk.file_path))
            .collect();
        paths.sort();
        paths.dedup();

        let mut files = Vec::with_capacity(paths.len());
        let mut directories = vec![root.clone()];
        for path in paths {
            let metadata = path.metadata().ok()?;
            files.push((path.clone(), metadata.len(), modified_nanos(&path)?));
            if let Some(parent) = path.parent() {
                directories.push(parent.to_path_buf());
            }
        }
        directories.sort();
        directories.dedup();
        let directories = directories
            .into_iter()
            .map(|path| modified_nanos(&path).map(|modified| (path, modified)))
            .collect::<Option<Vec<_>>>()?;
        Some(Self { files, directories })
    }

    fn is_current(&self) -> bool {
        self.files.iter().all(|(path, len, modified)| {
            path.metadata().is_ok_and(|metadata| metadata.len() == *len)
                && modified_nanos(path) == Some(*modified)
        }) && self
            .directories
            .iter()
            .all(|(path, modified)| modified_nanos(path) == Some(*modified))
    }
}

impl ServerState {
    fn new(
        model: Option<String>,
        content_scope: crate::file_walker::ContentScope,
        default_path: Option<PathBuf>,
        rerank_mode: String,
    ) -> Self {
        // Implicit-root fallback: literal --path wins, else the process cwd.
        // Captured once at startup so a later chdir cannot silently retarget
        // implicit searches; the resolved value is surfaced in every response.
        let default_root = default_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| {
                std::env::current_dir()
                    .map(|d| d.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| ".".to_string())
            });
        // Prewarm mirrors upstream semble's `_load_and_prewarm`: stage the
        // embedding model while the server loop starts, so agents do not pay
        // the load on their first call.
        let prewarmed = std::sync::Arc::new(std::sync::Mutex::new(None));
        let prewarm_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        {
            let slot = std::sync::Arc::clone(&prewarmed);
            let done = std::sync::Arc::clone(&prewarm_done);
            let model = model.clone();
            std::thread::spawn(move || {
                let loaded = crate::encoder::StaticEncoder::load(model.as_deref()).ok();
                if let Ok(mut guard) = slot.lock() {
                    *guard = loaded;
                }
                done.store(true, std::sync::atomic::Ordering::Release);
            });
        }
        // Depth mode: agents read the returned snippets directly (they are
        // the payload, not pointers), so one search should carry the
        // cross-file coverage the question needs - a second non-overlapping
        // chunk per file (OCE CoverageSelector-style backfill). CLI and
        // benchmark paths keep the default 1, so ranking benchmarks are
        // untouched; this is set once per process instead of per call so no
        // tool call ever mutates shared state mid-flight.
        crate::ranking::set_coverage_max_per_file(2);
        // With an explicit --path, the default repository index is built in
        // the background while the server loop starts; the first tool call
        // adopts it instead of paying the cold build (seconds on large repos).
        let prewarmed_index = std::sync::Arc::new(std::sync::Mutex::new(None));
        if let Some(root) = default_path.as_ref() {
            let slot = std::sync::Arc::clone(&prewarmed_index);
            let encoder_slot = std::sync::Arc::clone(&prewarmed);
            let done = std::sync::Arc::clone(&prewarm_done);
            let root = root.to_string_lossy().into_owned();
            let scope = content_scope;
            std::thread::spawn(move || {
                use std::sync::atomic::Ordering;
                // Wait for the encoder stage; the index build needs it. If a
                // tool call took the encoder first, the race is lost and the
                // tool call builds the index itself - abort quietly.
                loop {
                    if done.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                let encoder = {
                    let Ok(mut guard) = encoder_slot.lock() else {
                        return;
                    };
                    match guard.take() {
                        Some(encoder) => encoder,
                        None => return,
                    }
                };
                let Ok(index) = SembleIndex::from_path(&root, Some(encoder), None, None, scope)
                else {
                    return;
                };
                let stamp = RepoStamp::capture(Path::new(&root), &index);
                let cache_key = format!("{root}\0{scope:?}");
                if let Ok(mut guard) = slot.lock() {
                    *guard = Some((cache_key, index, stamp));
                }
            });
        }
        Self {
            indexes: HashMap::new(),
            lru: std::collections::VecDeque::new(),
            model,
            default_root,
            content_scope,
            prewarmed,
            prewarm_done,
            prewarmed_index,
            rerank_mode,
        }
    }

    /// Evict least-recently-used indexes when the resident set exceeds the
    /// cap. Every index served stays in this process forever otherwise, and a
    /// daemon that has touched a few large repos holds 10GB+ of resident
    /// indexes (measured 2026-08-30: one 241k-chunk index alone is ~1.5GB
    /// warm). Evicted indexes reload from the disk cache on next use, so the
    /// cost is a warm load, not a rebuild.
    fn evict_lru(&mut self, keep: &str) {
        let cap = std::env::var("SEMBLE_MCP_MAX_INDEXES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .max(1);
        while self.indexes.len() >= cap {
            let Some(oldest) = self
                .lru
                .iter()
                .find(|k| *k != keep)
                .cloned()
            else {
                break;
            };
            self.lru.retain(|k| k != &oldest);
            self.indexes.remove(&oldest);
        }
    }

    fn index(&mut self, repo: &str, content_scope: crate::file_walker::ContentScope) -> Result<&SembleIndex> {
        let (index, _freshness) = self.index_with(repo, content_scope, false)?;
        Ok(index)
    }

    /// Resolve (and cache) the index for one repository, returning the trust
    /// state of what was handed out alongside it.
    ///
    /// `force_fresh` skips the throttle window: an agent that just edited files
    /// asks for a guaranteed re-check instead of guessing from the previous
    /// call's timestamp.
    fn index_with(
        &mut self,
        repo: &str,
        content_scope: crate::file_walker::ContentScope,
        force_fresh: bool,
    ) -> Result<(&SembleIndex, crate::types::Freshness)> {
        let cache_key = format!("{repo}\0{content_scope:?}");
        // Stamp validation is throttled: within the window the previous
        // check is trusted, so warm queries skip the per-file stat sweep
        // (~2 syscalls per indexed file — 32k stats per query on a 16k-file
        // repo). Past the window (or window disabled via =0) the full check
        // runs; staleness found there still triggers the normal rebuild.
        let window_ms: u64 = std::env::var("SEMBLE_STAMP_WINDOW_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2000);
        // Two facts decide the label: whether the tree was actually re-checked
        // for this call, and whether the source can be checked at all.
        let mut revalidated = false;
        let stale = self.indexes.get(&cache_key).is_some_and(|entry| {
            let within_window = !force_fresh
                && entry
                    .last_stamp_check
                    .is_some_and(|t| t.elapsed().as_millis() < window_ms as u128);
            if within_window {
                return false;
            }
            revalidated = true;
            entry
                .stamp
                .as_ref()
                .is_some_and(|stamp| !stamp.is_current())
        });
        if stale {
            self.indexes.remove(&cache_key);
        }
        let mut built_now = false;
        if !self.indexes.contains_key(&cache_key) {
            built_now = true;
            if is_git_url(repo) && !repo.starts_with("https://") && !repo.starts_with("http://") {
                anyhow::bail!("only http(s) git URLs are accepted by MCP");
            }
            if !is_git_url(repo) {
                if let Err(message) =
                    crate::utils::validate_root(std::path::Path::new(repo))
                {
                    anyhow::bail!("{message}");
                }
            }
            self.evict_lru(&cache_key);
            // A startup-prewarmed index for this exact (repo, scope) skips
            // both the encoder handoff and the cold build.
            if let Some((index, stamp)) = self.take_prewarmed_index(&cache_key) {
                self.indexes.insert(
                    cache_key.clone(),
                    CacheEntry {
                        index,
                        stamp,
                        last_stamp_check: Some(std::time::Instant::now()),
                    },
                );
            }
        }
        if built_now && !self.indexes.contains_key(&cache_key) {
            let encoder = Some(self.take_prewarmed().context("failed to load embedding model")?);
            let index = if is_git_url(repo) {
                SembleIndex::from_git(repo, None, encoder, None, None, content_scope)?
            } else {
                SembleIndex::from_path(repo, encoder, None, None, content_scope)?
            };
            let stamp = if is_git_url(repo) {
                None
            } else {
                RepoStamp::capture(Path::new(repo), &index)
            };
            self.indexes.insert(
                cache_key.clone(),
                CacheEntry {
                    index,
                    stamp,
                    last_stamp_check: Some(std::time::Instant::now()),
                },
            );
        } else if let Some(entry) = self.indexes.get_mut(&cache_key) {
            // Entry served from cache: refresh the throttle window so
            // consecutive warm calls skip the stat sweep.
            entry.last_stamp_check = Some(std::time::Instant::now());
        }
        // Refresh recency for the entry actually being used.
        self.lru.retain(|k| k != &cache_key);
        self.lru.push_back(cache_key.clone());
        let (unverifiable, index_freshness) = self
            .indexes
            .get(&cache_key)
            .map(|entry| (entry.stamp.is_none(), entry.index.freshness()))
            .unwrap_or_default();
        let freshness = if unverifiable {
            // Git-URL sources get no live stamp: the clone stays as first
            // fetched for the server's lifetime, so no later call can confirm
            // it. Saying so beats reporting a false `fresh`.
            crate::types::Freshness::Unverified
        } else if built_now {
            index_freshness
        } else if revalidated {
            crate::types::Freshness::Fresh
        } else {
            crate::types::Freshness::PossiblyStale
        };
        Ok((
            self.indexes
                .get(&cache_key)
                .map(|entry| &entry.index)
                .context("index disappeared while loading")?,
            freshness,
        ))
    }

    /// Consume the prewarmed default-root index when it matches this cache
    /// key; `None` means the background build has not landed (yet), raced
    /// away to a tool call, or targets a different (repo, scope).
    fn take_prewarmed_index(
        &self,
        cache_key: &str,
    ) -> Option<(SembleIndex, Option<RepoStamp>)> {
        let mut guard = self.prewarmed_index.lock().ok()?;
        let (key, index, stamp) = guard.take()?;
        if key == cache_key {
            Some((index, stamp))
        } else {
            // Not ours: put it back so the matching call can still adopt it.
            *guard = Some((key, index, stamp));
            None
        }
    }

    /// Consume the prewarmed encoder when it is ready; otherwise fall back to
    /// a synchronous load (the prewarm thread may still be running or may
    /// have failed - both are indistinguishable from "not staged yet").
    fn take_prewarmed(&self) -> anyhow::Result<crate::encoder::StaticEncoder> {
        use std::sync::atomic::Ordering;
        loop {
            if let Ok(mut guard) = self.prewarmed.lock() {
                if let Some(encoder) = guard.take() {
                    return Ok(encoder);
                }
            }
            if self.prewarm_done.load(Ordering::Acquire) {
                let encoder = match self.model.as_deref() {
                    Some(model) => StaticEncoder::load(Some(model)),
                    None => StaticEncoder::load(None),
                };
                return encoder.context("failed to load embedding model");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
}

fn tool_definitions() -> Value {
    let mut tools = json!([
        {
            "name": "search",
            "description": "Search a local repository or HTTPS git repository. Query guidance: (1) Preserve exact identifiers/function names verbatim. (2) For domain concepts, use the term AS IT APPEARS in the repo - if the codebase comments are Chinese (e.g. 发运单/件数/代发), include the Chinese term literally; do NOT paraphrase domain terms into generic English words (measured: generic English like save/validation/package pulls unrelated symbols and ranks worse than the repo's own Chinese term). (3) Generic English phrasing only helps the semantic channel on pure-concept queries with no repo-specific term. Results are one representative chunk per file: this is a RANKED SAMPLE, not an exhaustive match list - a symbol used in 200 files returns top_k files, and files the index refused (size limit) are invisible. The response carries `freshness` and any `skipped` counts so a miss can be told apart from 'not indexed'; for every occurrence of a literal, config key or regex use the agent's own grep/rg. The response includes a record_id: once you know which result actually helped (after reading files), call telemetry_feedback with it - positive judgements directly tune future ranking. Interpretation fields: `weak_match: true` means the query's vocabulary is absent from this corpus (BM25 zero-hit) - the sought functionality is probably not implemented here, look in another repository; `coverage` (0-1) is the IDF-weighted share of query terms the top results explain - a low value with results present means the window answers only part of the question, keep searching.",
            "inputSchema": {"type":"object", "required":["query"], "properties": {
                "query":{"type":"string"}, "repo":{"type":"string","description":"optional; omitting it searches the server's default path (--path or cwd)"}, "top_k":{"type":"integer","minimum":1},
                "content":{"type":"string","enum":["code","docs","all"],"description":"index scope override; default indexes code plus demoted docs/config"},
                "include_text_files":{"type":"boolean"},
                "context_lines":{"type":"integer","minimum":0,"maximum":200,"description":"surrounding source lines shown above/below each result chunk; default 6 so a chunk is self-contained (pass 0 for bare chunks)"},
                "refresh":{"type":"boolean","description":"force a re-check of the working tree before searching, bypassing the warm-cache throttle window; use right after editing files. The response reports the resulting `freshness`"},
                "globs":{"type":"array","items":{"type":"string"},"description":"query-time path scope, evaluated in order with the last matching rule winning: [\"src/**\",\"!src/generated/**\"]. A pattern without a slash matches the basename at any depth. Re-scoping costs no rebuild - retry with a different scope instead of re-indexing"},
                "queries":{"type":"array","items":{"type":"string"},"description":"extra query groups to run in this one call (query stays the first group). Without fuse the response returns `groups` instead of `results`, each with its own record_id; with fuse:true the groups merge into one rank-fused `results` list"},
                "fuse":{"type":"boolean","description":"merge `query` + `queries` into a single ranked list by reciprocal rank fusion. Raw scores are not comparable across queries, so ranks decide"},
                "langs":{"type":"array","items":{"type":"string"},"description":"restrict to these indexed languages (rust, python, typescript, ...). Files the chunker gave no language to never match"},
                "line_budget":{"type":"integer","minimum":0,"description":"total lines of result snippets to return; results are trimmed to fit this budget instead of capping by count. 0 (default) disables budgeting"},
                "output":{"type":"string","enum":["full","compact","outline"],"description":"response shape: full (default) returns chunk bodies plus context_lines of surrounding source; compact returns bare chunk bodies; outline returns one signature line per hit (smallest token footprint - use for first-pass structural scans, then re-search with full for the hits that matter)"},
                "rerank":{"type":"string","enum":["auto","on","off"],"description":"rerank the top candidates with the local LateOn-Code-edge cross-encoder (~100ms, +8pt class on English/code retrieval): auto (default) reranks non-CJK queries only, on forces it, off keeps first-stage ordering. When applied, result scores are rerank-derived [0,1] values and the response carries a rerank object"}
            }}
        },
        {
            "name": "navigate",
            "description": "Exact symbol FACTS over the syntax tree - no embeddings, no ranking noise, matches scored 1.0. Use this INSTEAD OF grep when you need: where a symbol is DEFINED (relation=definition), where it is referenced/assigned (relation=references, whole-word), which code CALLS it (relation=callers), which types implement/extend it (relation=implementations), or which tests cover it (relation=tests). This is the right tool for 'where is X defined/assigned/used' questions and works on any repo regardless of comment language. Note: 'references' finds textual whole-word occurrences including assignment sites, which is how you locate 'where is this field set'. It is also capped by top_k over indexed chunks, so an exhaustive occurrence audit still belongs to native rg.",
            "inputSchema": {"type":"object", "required":["symbol"], "properties": {
                "symbol":{"type":"string","description":"exact identifier, e.g. proxyPackageQty"},
                "relation":{"type":"string","enum":["definition","references","callers","implementations","tests"],"description":"default definition"},
                "top_k":{"type":"integer","minimum":1},
                "repo":{"type":"string","description":"optional; omitting it searches the server's default path (--path or cwd)"}
            }}
        },
        {
            "name": "find_related",
            "description": "Find semantically similar code for a known file and line.",
            "inputSchema": {"type":"object", "required":["file_path","line"], "properties": {
                "file_path":{"type":"string"}, "line":{"type":"integer","minimum":1}, "repo":{"type":"string","description":"optional; omitting it searches the server's default path (--path or cwd)"}, "top_k":{"type":"integer","minimum":1}
            }}
        },
        {
            "name": "deps",
            "description": "Return dependency and symbol information for a file: what it imports, what symbols it defines, and who depends on it.",
            "inputSchema": {"type":"object", "required":["file_path"], "properties": {"file_path":{"type":"string"},"repo":{"type":"string","description":"optional; omitting it uses the server's default path (--path or cwd)"},"tree":{"type":"boolean","description":"return the transitive dependency tree as ASCII (cycle marks included) instead of the flat list"},"max_depth":{"type":"integer","minimum":1,"description":"truncate the tree at this depth (with tree:true; deeper levels render as ...)"}}}
        },
        {
            "name": "impact",
            "description": "Return files affected by changing a file (transitive reverse dependencies). Run before edits to a shared module. With cochange:true, also appends git-history co-change partners: files with no static import edge that repeatedly changed in the same commits (recency-decayed) - the blast-radius signal static analysis cannot see.",
            "inputSchema": {"type":"object","required":["file_path"],"properties": {"file_path":{"type":"string"},"repo":{"type":"string","description":"optional; omitting it uses the server's default path (--path or cwd)"},"tree":{"type":"boolean","description":"return the reverse-dependency tree as ASCII instead of the flat list"},"max_depth":{"type":"integer","minimum":1,"description":"truncate the tree at this depth (with tree:true)"},"cochange":{"type":"boolean","description":"append git-history co-change partners (no static edge, joint commits, recency-decayed)"}}}
        },
        {
            "name": "tree",
            "description": "Token-cheap codebase map: the indexed file tree (gitignore-aware) rendered like the CLI tree command. Replaces ls -R / directory listing for orientation - hundreds of KB collapses to a few hundred bytes. Use it before searching when you need the lay of the land, and to pick scope for follow-up searches.",
            "inputSchema": {"type":"object", "properties": {
                "repo":{"type":"string","description":"optional; omitting it uses the server's default path (--path or cwd)"},
                "max_depth":{"type":"integer","minimum":1,"description":"cap directory depth"},
                "dirs_only":{"type":"boolean","description":"directories only, no files"},
                "symbols":{"type":"boolean","description":"append top-level symbol signatures per file (bigger output, still far smaller than reading files)"},
                "langs":{"type":"array","items":{"type":"string"},"description":"filter to these languages (rust, python, typescript, ...)"}
            }}
        },
        {
            "name": "digest",
            "description": "Compress build / test / install / CI output before reading it. Errors, file:line:col, tracebacks, panic stacks, and failed-step bodies are always preserved; progress lines collapse to counts. Pass the raw output of cargo/pnpm/tsc/pytest/go test/gradle/ruff/mypy/clang/make builds, test runs, or `gh run view --log-failed` - a 3.3 MB CI log shrinks to ~35 KB. Use this INSTEAD of pasting raw build output into context.",
            "inputSchema": {"type":"object", "required":["text"], "properties": {
                "text":{"type":"string","description":"raw build/test/CI output (stdout and stderr combined)"},
                "format":{"type":"string","description":"force a handler: cargo|pnpm|tsc|pytest|ci|go|gradle|ruff|mypy|compiler. Omit to auto-detect"}
            }}
        },
        {
            "name": "status",
            "description": "Report which indexes this server has resident for a repository: file/chunk counts, languages, freshness, and skipped-file counts. Use it to tell 'the index cannot see this file' apart from 'the file does not exist' after a search miss. A search call builds or refreshes indexes on demand, so cached:false only means not-yet-searched.",
            "inputSchema": {"type":"object", "properties": {
                "repo":{"type":"string","description":"optional; omitting it uses the server's default path (--path or cwd)"}
            }}
        },
        {
            "name": "telemetry_feedback",
            "description": "Rate a prior search's usefulness using its record_id: 4-5 = a listed file actually answered the task, 0-1 = results were misleading, 2-3 = partially helpful. Stored locally only; these judgements are the training signal for ranking improvements.",
            "inputSchema": {"type":"object", "required":["record_id","rating"], "properties": {"record_id":{"type":"string"},"rating":{"type":"integer","minimum":0,"maximum":5},"note":{"type":"string"}}}
        }
    ]);
    // All tools are pure reads over local state except telemetry_feedback,
    // which appends to the local telemetry file. Clients that honour MCP tool
    // annotations can auto-approve the read-only set.
    for tool in tools.as_array_mut().expect("tools array") {
        if tool["name"].as_str() != Some("telemetry_feedback") {
            tool["annotations"] = json!({"readOnlyHint": true});
        }
    }
    tools
}

fn response(id: Option<&Value>, result: Value) -> Value {
    json!({"jsonrpc":"2.0", "id":id.cloned().unwrap_or(Value::Null), "result":result})
}

fn error_response(id: Option<&Value>, message: impl Into<String>) -> Value {
    json!({"jsonrpc":"2.0", "id":id.cloned().unwrap_or(Value::Null), "error":{"code":-32000,"message":message.into()}})
}

fn text_result(value: Value) -> Value {
    json!({"content":[{"type":"text","text":serde_json::to_string(&value).unwrap_or_else(|_| "{}".into())}]})
}

/// Response shape for MCP search results (the CLI --outline / --compact /
/// full-body tiers, applied per call so an agent controls token spend).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Projection {
    /// Depth mode: chunk bodies plus surrounding context lines.
    Full,
    /// Bare chunk bodies, no context attach.
    Compact,
    /// One signature line per hit; no bodies, no context.
    Outline,
}

/// One query group's MCP payload: projected results (with optional
/// surrounding-source context), the set-level interpretation fields
/// (related_symbols / weak_match / broad), plus the telemetry record for
/// that query.
fn mcp_group_payload(
    index: &SembleIndex,
    repo: &str,
    query: &str,
    top_k: usize,
    elapsed_ms: u128,
    context_lines: usize,
    projection: Projection,
    rerank_info: Option<&crate::rerank::RerankInfo>,
    output: &crate::types::SearchOutput,
) -> Value {
    let results = &output.results;
    let record_id = record_search("mcp", repo, query, top_k, elapsed_ms, results);
    let json_results = match projection {
        Projection::Outline => serde_json::json!(results
            .iter()
            .map(|r| {
                let match_nums: Vec<usize> =
                    r.match_lines.iter().map(|m| m.line).collect();
                let signature =
                    crate::outline::extract_signature_near(&r.chunk.content, r.chunk.start_line, &match_nums)
                        .unwrap_or_else(|| format!("(lines {}-{})", r.chunk.start_line, r.chunk.end_line));
                serde_json::json!({
                    "file_path": r.chunk.file_path,
                    "start_line": r.chunk.start_line,
                    "end_line": r.chunk.end_line,
                    "score": r.score,
                    "match_count": r.match_lines.len(),
                    "signature": signature,
                })
            })
            .collect::<Vec<_>>()),
        Projection::Compact => serde_json::to_value(results).unwrap_or(serde_json::json!([])),
        Projection::Full if context_lines == 0 => {
            serde_json::to_value(results).unwrap_or(serde_json::json!([]))
        }
        Projection::Full => {
        let mut items: Vec<serde_json::Value> = Vec::with_capacity(results.len());
        for r in results {
            let mut v = serde_json::to_value(r).unwrap_or(serde_json::json!(null));
            if let Some(ctx) =
                index.read_snippet_context(&r.chunk.file_path, r.chunk.start_line, r.chunk.end_line, context_lines)
            {
                if let Some(obj) = v.as_object_mut() {
                    obj.insert("context".to_string(), serde_json::json!(ctx));
                }
            }
            items.push(v);
        }
        serde_json::json!(items)
        }
    };
    let mut payload = json!({ "record_id": record_id, "query": query, "results": json_results });
    if let Some(obj) = payload.as_object_mut() {
        // Present only when reranking happened; scores are MaxSim-derived
        // [0,1] values then, not first-stage fusion scores.
        if let Some(info) = rerank_info {
            obj.insert("rerank".to_string(), serde_json::to_value(info).unwrap_or(json!(null)));
        }
        // Grep leads: referenced here, defined in this codebase, not shown.
        if !output.related_symbols.is_empty() {
            obj.insert(
                "related_symbols".to_string(),
                serde_json::to_value(&output.related_symbols).unwrap_or(serde_json::json!([])),
            );
        }
        // Stated only when true, so absence is the signal — same contract as
        // the freshness/skip fields.
        if output.weak_match {
            obj.insert("weak_match".to_string(), json!(true));
        }
        if output.broad {
            obj.insert("broad".to_string(), json!(true));
        }
        // IDF-weighted query coverage: how much of the question the top
        // results explain. Present when measurable; a low value with
        // non-empty results tells the agent to keep looking.
        if let Some(cov) = output.coverage {
            obj.insert("coverage".to_string(), json!((cov * 1000.0).round() / 1000.0));
        }
    }
    payload
}

fn call_tool(state: &mut ServerState, name: &str, args: &Value) -> Result<Value> {
    match name {
        "search" => {
            let query = args
                .get("query")
                .and_then(Value::as_str)
                .context("query is required")?;
            let repo = args
                .get("repo")
                .and_then(Value::as_str)
                .unwrap_or_else(|| state.default_root.as_str())
                .to_string();
            let top_k = args.get("top_k").and_then(Value::as_u64).unwrap_or(10) as usize;
            // Per-call override wins; otherwise the server-wide scope applies.
            let content_scope = match args.get("content").and_then(Value::as_str) {
                Some("code") => crate::file_walker::ContentScope::Code,
                Some("docs") => crate::file_walker::ContentScope::Docs,
                Some("all") => crate::file_walker::ContentScope::All,
                _ => state.content_scope,
            };
            let started = Instant::now();
            let _ = args
                .get("include_text_files")
                .and_then(Value::as_bool)
                .map(|b| b);
            let line_budget = args
                .get("line_budget")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            // Output projection: "full" (default) is the depth mode with
            // surrounding context; "compact" drops the context attach;
            // "outline" keeps one signature line per hit - the same -47%
            // tier the CLI --outline mode buys, for first-pass scans.
            let projection = match args.get("output").and_then(Value::as_str) {
                Some("outline") => Projection::Outline,
                Some("compact") => Projection::Compact,
                _ => Projection::Full,
            };
            let context_lines = args
                .get("context_lines")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                // Depth-mode default: OCE's formatted_retrieval ships full
                // function bodies so the agent rarely needs a follow-up read;
                // semble's chunks are trimmed windows, so without surrounding
                // lines the agent pays an extra read per result (measured:
                // 2 reads in the jcfx Q3 session just to see call context).
                // 6 lines above/below makes a chunk self-contained enough to
                // judge without a second call, at ~30% payload growth.
                .unwrap_or(6);
            let started = Instant::now();
            // An agent that just wrote files can demand a re-check instead of
            // inheriting the throttle window of the previous call.
            let force_fresh = args.get("refresh").and_then(Value::as_bool).unwrap_or(false);
            // Query-time scope: narrowing lives here, not in the index, so an
            // agent can retry with a different scope without a rebuild.
            let str_list = |key: &str| -> Vec<String> {
                args.get(key)
                    .and_then(Value::as_array)
                    .map(|items| {
                        items
                            .iter()
                            .filter_map(|v| v.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let scope = crate::scope::QueryScope::new(&str_list("globs"), &str_list("langs"))
                .map_err(anyhow::Error::msg)?;
            let scope = (!scope.is_empty()).then_some(scope);
            // Per-call rerank override; resolved before the index borrow so
            // the server default can be copied out cleanly.
            let rerank_mode = args
                .get("rerank")
                .and_then(Value::as_str)
                .filter(|v| matches!(*v, "off" | "auto" | "on"))
                .map(str::to_string)
                .unwrap_or_else(|| state.rerank_mode.clone());
            let (index, freshness) = state.index_with(&repo, content_scope, force_fresh)?;
            // Extra query groups reuse the index already resolved here; `query`
            // stays required so existing callers see no change.
            let mut all_queries = vec![query.to_string()];
            for extra in str_list("queries") {
                if !extra.trim().is_empty() && !all_queries.contains(&extra) {
                    all_queries.push(extra);
                }
            }
            let fuse = args.get("fuse").and_then(Value::as_bool).unwrap_or(false);
            let mut groups: Vec<Value> = Vec::new();
            let mut lists: Vec<Vec<crate::types::SearchResult>> = Vec::new();
            // (weak_match, broad) per group; the fused payload needs them
            // because fusion re-picks from per-group result lists.
            let mut group_flags: Vec<(bool, bool)> = Vec::new();
            for q in &all_queries {
                let group_started = Instant::now();
                // With reranking on, retrieve a wider pool: the cross-encoder
                // reorders more candidates than the caller asked to see.
                let pool_k = if rerank_mode == "off" {
                    top_k
                } else {
                    top_k.max(crate::rerank::RERANK_POOL)
                };
                let mut output = index.search(q, pool_k, None, scope.as_ref());
                let rerank_info = crate::rerank::apply_rerank(q, &mut output.results, top_k, &rerank_mode);
                output.results = crate::search::fit_results_to_line_budget(
                    std::mem::take(&mut output.results),
                    line_budget.unwrap_or(0),
                );
                let elapsed = group_started.elapsed().as_millis();
                group_flags.push((output.weak_match, output.broad));
                lists.push(output.results.clone());
                groups.push(mcp_group_payload(
                    index,
                    &repo,
                    q,
                    top_k,
                    elapsed,
                    context_lines,
                    projection,
                    rerank_info.as_ref(),
                    &output,
                ));
            }
            let mut payload = if all_queries.len() == 1 {
                groups.pop().unwrap_or_else(|| json!({"results": []}))
            } else if fuse {
                // Scores are per-group normalised, so the merged list is built
                // from ranks, not from the raw numbers.
                let merged = crate::search::fuse_groups(&lists, top_k.max(1));
                // Fusion re-picks spans, so the grep leads are recomputed
                // against the merged list.
                let related = crate::search::related_symbol_hints(&merged, index.chunks());
                let weak_match =
                    group_flags.iter().all(|&(weak, _)| weak) && !merged.is_empty();
                let broad = group_flags.iter().any(|&(_, broad)| broad);
                // Coverage over the fused head, keyed by the joined query.
                let coverage = crate::search::query_coverage(
                    &all_queries.join(" "),
                    &merged,
                    index.bm25(),
                    3,
                );
                let elapsed = started.elapsed().as_millis();
                let joined = all_queries.join(" + ");
                let mut one = mcp_group_payload(
                    index,
                    &repo,
                    &joined,
                    top_k,
                    elapsed,
                    context_lines,
                    projection,
                    None,
                    &crate::types::SearchOutput {
                        related_symbols: related,
                        weak_match,
                        broad,
                        results: merged,
                        coverage,
                    },
                );
                one["queries"] = json!(all_queries);
                one
            } else {
                // One entry per group, each with its own record_id. Deliberately
                // no top-level `results`: duplicating the groups would double
                // the context an agent paid for.
                json!({ "groups": groups })
            };
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("repo_resolved".to_string(), json!(repo));
                // Stated on every response: a ranked sample whose index may
                // lag the tree reads differently from a verified one.
                obj.insert("freshness".to_string(), json!(freshness.as_str()));
                if let Some(scope) = scope.as_ref() {
                    let (files, chunks) = index.scope_summary(scope);
                    obj.insert(
                        "scope".to_string(),
                        json!({"rules":scope.describe(),"files":files,"chunks":chunks}),
                    );
                }
                let skipped = index.skipped_files();
                if !skipped.is_empty() {
                    obj.insert(
                        "skipped".to_string(),
                        json!({"count":skipped.count,"max_bytes":skipped.max_bytes}),
                    );
                }
            }
            Ok(text_result(payload))
        }
        "navigate" => {
            // Exact symbol resolution over the syntax-tree metadata; no
            // embedding model involved, matches are facts not rankings.
            let repo = args
                .get("repo")
                .and_then(Value::as_str)
                .unwrap_or_else(|| state.default_root.as_str())
                .to_string();
            let symbol = args.get("symbol").and_then(Value::as_str).context("symbol is required")?;
            let relation = args.get("relation").and_then(Value::as_str).unwrap_or("definition");
            let top_k = args.get("top_k").and_then(Value::as_u64).unwrap_or(20) as usize;
            let index = state.index(&repo, state.content_scope)?;
            let results =
                index.navigate(symbol, relation, top_k.max(1), None);
            let files: Vec<&str> = results.iter().map(|r| r.chunk.file_path.as_str()).collect();
            let _ = record_touch("mcp", &repo, "navigate", Some(symbol), &files);
            Ok(text_result(json!({
                "total": results.len(),
                "results": results.iter().map(|r| json!({
                    "file_path": r.chunk.file_path,
                    "start_line": r.chunk.start_line,
                    "end_line": r.chunk.end_line,
                    "score": r.score,
                })).collect::<Vec<_>>(),
                "repo_resolved": repo,
            })))
        }
        "find_related" => {
            let repo = args
                .get("repo")
                .and_then(Value::as_str)
                .unwrap_or_else(|| state.default_root.as_str())
                .to_string();
            let file_path = args
                .get("file_path")
                .and_then(Value::as_str)
                .context("file_path is required")?;
            let line = args
                .get("line")
                .and_then(Value::as_u64)
                .context("line is required")? as usize;
            let top_k = args.get("top_k").and_then(Value::as_u64).unwrap_or(5) as usize;
            let index = state.index(&repo, state.content_scope)?;
            let Some(resolution) = resolve_chunk_detailed(index.chunks(), file_path, line) else {
                let ranges = file_chunk_ranges(index.chunks(), file_path);
                let hint = if ranges.is_empty() {
                    format!(
                        "No indexed chunks found for {file_path}. It may not be part of the index; try `search` instead."
                    )
                } else {
                    let list = ranges
                        .iter()
                        .map(|(s, e)| format!("{s}-{e}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!(
                        "No chunk at {file_path}:{line}. Indexed line ranges in this file: {list}. Try a line inside a range, or use search."
                    )
                };
                return Ok(error_response(None, hint));
            };
            let rel = index.find_related(resolution.chunk, top_k.max(1));
            let rel_files: Vec<&str> = rel.iter().map(|r| r.chunk.file_path.as_str()).collect();
            // Anchor = the input file the agent already reached for; that alone
            // marks the *prior* search that surfaced it as adopted.
            let _ = record_touch("mcp", &repo, "find_related", Some(file_path), &rel_files);
            Ok(text_result(
                json!({"results":rel, "repo_resolved":repo}),
            ))
        }
        "deps" | "impact" => {
            let repo = args
                .get("repo")
                .and_then(Value::as_str)
                .unwrap_or_else(|| state.default_root.as_str())
                .to_string();
            let file_path = args
                .get("file_path")
                .and_then(Value::as_str)
                .context("file_path is required")?;
            // ASCII tree mode mirrors the CLI --tree / --max-depth: transitive
            // forward (deps) or reverse (impact) chains with cycle marks.
            let as_tree = args.get("tree").and_then(Value::as_bool).unwrap_or(false);
            let max_depth = args
                .get("max_depth")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            let index = state.index(&repo, state.content_scope)?;
            if as_tree {
                let reverse = name == "impact";
                let rendered =
                    crate::render_dep_tree(index.graph(), file_path, max_depth, reverse);
                let touched: Vec<&str> = vec![file_path];
                let _ = record_touch("mcp", &repo, name, Some(file_path), &touched);
                return Ok(text_result(json!({
                    "file_path": file_path,
                    "direction": if reverse { "dependents" } else { "dependencies" },
                    "tree": rendered,
                    "repo_resolved": repo,
                })));
            }
            if name == "deps" {
                let deps_node = index.graph().deps(file_path);
                let dependents = index.graph().dependents(file_path);
                let dep_files: Vec<&str> = deps_node
                    .map(|n| n.depends_on.iter().map(|s| s.as_str()).collect())
                    .unwrap_or_default();
                let mut touched: Vec<&str> = vec![file_path];
                touched.extend(dep_files.iter().copied());
                touched.extend(dependents.iter().copied());
                let _ = record_touch("mcp", &repo, "deps", Some(file_path), &touched);
                Ok(text_result(
                    json!({"file_path":file_path,"deps":deps_node,"dependents":dependents,"repo_resolved":repo}),
                ))
            } else {
                let affected = index.graph().impact(file_path);
                // Opt-in co-change partners (CLI --cochange parity): files
                // with no static edge that repeatedly changed in the same
                // commits. Static impact ordering is untouched.
                let cochange = if args.get("cochange").and_then(Value::as_bool).unwrap_or(false) {
                    let root = std::path::Path::new(&repo)
                        .canonicalize()
                        .unwrap_or_else(|_| std::path::PathBuf::from(&repo));
                    let history = crate::cochange::cochange_history(&root);
                    crate::cochange::cochange_partners(&history, file_path, &affected)
                } else {
                    Vec::new()
                };
                let aff_strs: Vec<&str> = affected.iter().map(|s| s.as_str()).collect();
                let _ = record_touch(
                    "mcp",
                    &repo,
                    "impact",
                    Some(file_path),
                    &{ let mut v: Vec<&str> = vec![file_path]; v.extend(aff_strs); v },
                );
                let mut payload = json!({"file_path":file_path,"affected":affected,"repo_resolved":repo});
                if !cochange.is_empty() {
                    if let Some(obj) = payload.as_object_mut() {
                        obj.insert("cochange".to_string(), json!(cochange.iter().map(|(p, w)| json!({
                            "partner": p, "weight": (w * 1000.0).round() / 1000.0,
                        })).collect::<Vec<_>>()));
                    }
                }
                Ok(text_result(payload))
            }
        }
        "telemetry_feedback" => {
            let record_id = args
                .get("record_id")
                .and_then(Value::as_str)
                .context("record_id is required")?;
            let rating = args
                .get("rating")
                .and_then(Value::as_i64)
                .context("rating is required")? as i8;
            let note = args.get("note").and_then(Value::as_str);
            record_feedback(record_id, rating, note)?;
            Ok(text_result(json!({"ok":true})))
        }
        "tree" => {
            let repo = args
                .get("repo")
                .and_then(Value::as_str)
                .unwrap_or_else(|| state.default_root.as_str())
                .to_string();
            let max_depth = args
                .get("max_depth")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            let dirs_only = args.get("dirs_only").and_then(Value::as_bool).unwrap_or(false);
            let symbols = args.get("symbols").and_then(Value::as_bool).unwrap_or(false);
            let langs: Vec<String> = args
                .get("langs")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let index = state.index(&repo, state.content_scope)?;
            let opts = crate::tree::TreeOptions {
                dirs_only,
                max_depth,
                symbols,
                langs: (!langs.is_empty()).then_some(langs.as_slice()),
            };
            let rendered = crate::tree::render(index.chunks(), index.graph(), &opts);
            let files = index.stats().indexed_files;
            let _ = record_touch("mcp", &repo, "tree", None, &[]);
            Ok(text_result(json!({
                "tree": rendered,
                "files": files,
                "repo_resolved": repo,
            })))
        }
        "digest" => {
            let text = args
                .get("text")
                .and_then(Value::as_str)
                .context("text is required")?;
            const MAX_DIGEST_INPUT: usize = 16 * 1024 * 1024;
            if text.len() > MAX_DIGEST_INPUT {
                anyhow::bail!(
                    "digest input too large: {} bytes (max {}); truncate or split the log first",
                    text.len(),
                    MAX_DIGEST_INPUT
                );
            }
            let started = Instant::now();
            let format_hint = args
                .get("format")
                .and_then(Value::as_str)
                .and_then(crate::digest::Format::parse);
            let fmt = format_hint.unwrap_or_else(|| crate::digest::detect(text));
            let compressed = crate::digest::digest(text, fmt);
            Ok(text_result(json!({
                "format": fmt.as_str(),
                "format_forced": format_hint.is_some(),
                "raw_bytes": text.len(),
                "digest_bytes": compressed.len(),
                "elapsed_ms": started.elapsed().as_millis(),
                "digest": compressed,
            })))
        }
        "status" => {
            let repo = args
                .get("repo")
                .and_then(Value::as_str)
                .unwrap_or_else(|| state.default_root.as_str())
                .to_string();
            // Report only what is resident in this server process: building
            // an index here would defeat the point of asking "is it ready".
            let entries: Vec<Value> = state
                .indexes
                .iter()
                .filter(|(key, _)| key.split('\0').next() == Some(repo.as_str()))
                .map(|(key, entry)| {
                    let scope = key.split('\0').nth(1).unwrap_or("All");
                    let stats = entry.index.stats();
                    let mut languages: Vec<(String, usize)> =
                        stats.languages.into_iter().collect();
                    languages.sort_by(|a, b| b.1.cmp(&a.1));
                    let skipped = entry.index.skipped_files();
                    json!({
                        "scope": scope,
                        "files": stats.indexed_files,
                        "chunks": stats.total_chunks,
                        "languages": languages
                            .iter()
                            .take(8)
                            .map(|(lang, n)| json!({"lang": lang, "files": n}))
                            .collect::<Vec<_>>(),
                        "freshness": entry.index.freshness().as_str(),
                        "skipped": skipped.count,
                    })
                })
                .collect();
            Ok(text_result(json!({
                "repo": repo,
                "model": state.model,
                "cached": !entries.is_empty(),
                "entries": entries,
                "note": "status lists indexes resident in this server process; a search call builds or refreshes on demand and states freshness in its response",
            })))
        }
        _ => anyhow::bail!("unknown tool: {name}"),
    }
}

/// Run an MCP JSON-RPC server over stdin/stdout.
pub fn serve_stdio(
    model: Option<String>,
    rerank_mode: String,
    content_scope: crate::file_walker::ContentScope,
    default_path: Option<PathBuf>,
) -> Result<()> {
    // Keep local telemetry from changing the repository root directory mtime
    // after the first index stamp is captured.
    let _ = std::fs::create_dir_all(".semble");
    // One session id per server process so all searches + feedback from one
    // agent session chain together for offline analysis. Prefer pi's own
    // session identity (PI_SESSION_FILE) when present: that ties every
    // semble call across a single pi conversation to one id, and survives an
    // MCP server restart within the same session. Fall back to a process-
    // scoped id otherwise (standalone `semble_rs mcp`).
    let session_id = std::env::var("PI_SESSION_FILE")
        .ok()
        .and_then(|p| {
            std::path::Path::new(&p)
                .file_stem()
                .and_then(|s| s.to_str())
                .map(|s| format!("pi-{s}"))
        })
        .unwrap_or_else(|| {
            format!(
                "mcp-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis())
                    .unwrap_or(0)
            )
        });
    crate::telemetry::set_telemetry_session(&session_id);
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout());
    let rerank_mode = if matches!(rerank_mode.as_str(), "off" | "auto" | "on") {
        rerank_mode
    } else {
        "auto".to_string()
    };
    // Stage the reranker in the background: download+load overlaps with the
    // first tool calls, so the first reranked query does not pay for it.
    if rerank_mode != "off" {
        std::thread::spawn(crate::rerank::preload);
    }
    let mut state = ServerState::new(model, content_scope, default_path, rerank_mode);
    let mut protocol_version = "2024-11-05";
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let request: Value = match serde_json::from_str(&line) {
            Ok(value) => value,
            Err(error) => {
                writeln!(
                    stdout,
                    "{}",
                    error_response(None, format!("invalid JSON: {error}"))
                )?;
                stdout.flush()?;
                continue;
            }
        };
        if request
            .get("method")
            .and_then(Value::as_str)
            .is_some_and(|method| method.starts_with("notifications/"))
        {
            // Notifications carry no id and are never answered.
            continue;
        }
        let id = request.get("id");
        let result = match request.get("method").and_then(Value::as_str) {
            Some("initialize") => {
                // Echo the client's requested version when this server speaks
                // it, so newer clients get structured tool results
                // (structuredContent) instead of a text-only downgrade.
                let requested = request
                    .get("params")
                    .and_then(|p| p.get("protocolVersion"))
                    .and_then(Value::as_str)
                    .unwrap_or("2024-11-05");
                protocol_version = match requested {
                    "2025-06-18" => "2025-06-18",
                    "2025-03-26" => "2025-03-26",
                    _ => "2024-11-05",
                };
                response(
                id,
                json!({
                    "protocolVersion":protocol_version,
                    "capabilities":{"tools":{}},
                    "serverInfo":{"name":"semble_rs","version":env!("CARGO_PKG_VERSION")},
                    "instructions":"semble_rs: fast hybrid code search (BM25 + static embeddings) over a local repo. QUERY LANGUAGE RULE - match the repo's own vocabulary: (1) Always preserve exact identifiers/function names verbatim. (2) If the codebase comments/docs are Chinese (or any non-English), include the repo's own domain term literally in your query (e.g. 发运单, 件数, 三明代发) - BM25 matches those comments exactly and this measured BETTER than paraphrasing into English. (3) Do NOT paraphrase domain terms into generic English words: generic save/validation/package measured pulling unrelated symbols (ValidationUtils, TenantPackageController) and ranked worse than the repo's own Chinese term. (4) Generic English phrasing only helps the semantic channel for pure-concept queries with no repo-specific term; you may add an English variant alongside, but keep the repo's own term first. Workflow: call `search` for natural-language or keyword exploration; each response carries a `record_id`. After you have used the results and know which file actually answered the task, optionally call `telemetry_feedback` with that record_id and rating (0-1 misleading, 2-3 partial, 4-5 solved it) plus an optional note. Judgements are stored locally in the semble_rs cache directory - they never leave the machine - and are the ground-truth signal for future ranking improvements. USE `navigate` for exact symbol questions - where is X defined / where is it referenced or assigned (relation=references finds assignment sites) / who calls it / what implements it / which tests cover it; it returns syntax-tree facts (score 1.0), not rankings, and does not need grep. For complex questions, issue 2-3 searches with different phrasings (the repo's own domain terms, error terms, config terms) instead of one overloaded query - each response is fast, and the chains are logged so the best phrasing patterns improve future ranking. When your session targets one repository, start the server with --path and omit `repo` in tool calls; every response carries `repo_resolved` naming the repository actually searched."
                })
                )
            }
            Some("tools/list") => response(id, json!({"tools":tool_definitions()})),
            // Spec: every server answers ping with an empty result.
            Some("ping") => response(id, json!({})),
            Some("tools/call") => match (
                request
                    .get("params")
                    .and_then(|p| p.get("name"))
                    .and_then(Value::as_str),
                request
                    .get("params")
                    .and_then(|p| p.get("arguments"))
                    .unwrap_or(&Value::Object(Default::default())),
            ) {
                (Some(name), args) => match call_tool(&mut state, name, args) {
                    Ok(value) => {
                        if protocol_version == "2024-11-05" {
                            response(id, value)
                        } else {
                            // 2025-03-26+: the same payload rides both the
                            // human-readable content block and
                            // structuredContent, so programmatic clients read
                            // typed JSON instead of re-parsing text.
                            let text = value
                                .get("content")
                                .and_then(|c| c.get(0))
                                .and_then(|block| block.get("text"))
                                .and_then(Value::as_str)
                                .unwrap_or("{}");
                            let structured =
                                serde_json::from_str::<Value>(text).unwrap_or(json!({}));
                            let mut result = value;
                            if structured.is_object() {
                                result["structuredContent"] = structured;
                            }
                            response(id, result)
                        }
                    }
                    Err(error) => error_response(id, error.to_string()),
                },
                _ => error_response(id, "tools/call requires params.name"),
            },
            Some(method) => error_response(id, format!("unsupported method: {method}")),
            None => error_response(id, "missing method"),
        };
        writeln!(stdout, "{result}")?;
        stdout.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::SystemTime;

    #[test]
    fn repo_stamp_detects_file_changes() {
        let path = std::env::temp_dir().join(format!(
            "semble-mcp-stamp-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock before epoch")
                .as_nanos()
        ));
        fs::write(&path, "before").expect("create stamp file");
        let stamp = RepoStamp {
            files: vec![(
                path.clone(),
                fs::metadata(&path).expect("metadata").len(),
                modified_nanos(&path).expect("mtime"),
            )],
            directories: Vec::new(),
        };
        assert!(stamp.is_current());
        fs::write(&path, "after with a different length").expect("modify stamp file");
        assert!(!stamp.is_current());
        let _ = fs::remove_file(path);
    }
}
