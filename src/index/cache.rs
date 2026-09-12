use rayon::prelude::*;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::UNIX_EPOCH;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::file_walker::{filter_extensions_scoped, walk_files, walk_files_scoped};
use crate::graph::DependencyGraph;
use crate::types::Chunk;

// v4: BM25 postings persisted to a binary sidecar; warm starts load it
// instead of re-tokenizing every chunk (was ~450ms on django-sized repos).
// v5: CJK runs indexed as overlapping bigrams; bump rebuilds BM25 sidecars
// whose postings were built from whole-run tokens.
// v8: root_path recorded in the payload and a .meta.json sidecar written
// per entry, enabling lazy orphan cleanup (repos that no longer exist).
// v10: bincode payload + pre-normalized embedding sidecar. Older caches
// stored unnormalized rows that the warm path would silently misread.
// v12: FileStamp carries a 128-bit blake3 content hash; the incremental
// diff re-verifies metadata-dirty files by content so mtime-only touches
// (checkout, rsync, IDE rewrite) no longer trigger a full refresh.
// v13: embedding_input prep (whitespace minify + identity header) folds
// into the cache key; cached rows from prior input shapes are dropped.
// v14: Chunk.scope field added (enclosing-container chain for the embedding
// header v2). Payload structure changes, so old caches are dropped.
// v15: prose files index up to MAX_PROSE_BYTES instead of the flat 1 MiB cap,
// so large Markdown documents now contribute chunks. Stamps are unchanged by
// that, meaning a v14 payload would keep claiming to cover a tree it never
// read - rebuild rather than trust it.
// 17: path-document vectors (per-file semantic path recall) persisted in a
// new .pathdocs.f32le sidecar; bump forces a rebuild so every cache carries
// the channel instead of mixing warm and cold behavior.
pub(crate) const CACHE_VERSION: u32 = 20;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct FileStamp {
    pub relative_path: String,
    pub size: u64,
    pub modified_nanos: u128,
    /// 128-bit blake3 truncation of the file bytes, captured when the stamp
    /// is built (cold build) or backfilled on first metadata-dirty verify.
    /// `None` only on legacy stamps that predate v12; the verifier computes
    /// and fills it instead of failing.
    #[serde(default)]
    pub content_hash: Option<[u8; 16]>,
}

/// 128-bit blake3 truncation of `bytes`.
pub(crate) fn content_hash_128(bytes: &[u8]) -> [u8; 16] {
    let full = blake3::hash(bytes);
    let mut out = [0u8; 16];
    out.copy_from_slice(&full.as_bytes()[..16]);
    out
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct CachedIndex {
    pub version: u32,
    pub model_id: String,
    /// Absolute path of the indexed repository, for lazy orphan cleanup.
    #[serde(default)]
    pub root_path: String,
    pub content_scope: String,
    pub files: Vec<FileStamp>,
    pub chunks: Vec<Chunk>,
    /// Row count times `embedding_dim`; raw values live in the sidecar file.
    pub embedding_count: usize,
    pub embedding_dim: usize,
    /// Embedding-input shape version: minify + header settings fold in here so
    /// a settings change invalidates cached rows instead of silently mixing
    /// old-format and new-format rows inside one index during refresh.
    #[serde(default)]
    pub embed_input_ver: u8,
    pub graph: DependencyGraph,
    /// Corpus-mined mapping: CJK bigram -> Latin code tokens seen in the same
    /// chunk, strongest first. Empty for repositories without CJK comments.
    #[serde(default)]
    pub cjk_expansion: Vec<(String, Vec<String>)>,
}

/// Embedded-input shape version tag. Any change to the input prep (minify
/// on/off, header on/off, header format) must bump this - a mismatch makes
/// incremental refresh fall back to a full rebuild rather than mixing rows.
pub(crate) fn embed_input_version() -> u8 {
    let mut v = 0u8;
    if std::env::var_os("SEMBLE_EMBED_MINIFY").is_none_or(|e| e != "off")
        && std::env::var_os("SEMBLE_EMBED_HEADER").is_none_or(|e| e != "off")
    {
        v |= 0b01; // minify
        v |= 0b10; // header
    } else if std::env::var_os("SEMBLE_EMBED_MINIFY").is_none_or(|e| e != "off") {
        v |= 0b01; // minify only
    } else if std::env::var_os("SEMBLE_EMBED_HEADER").is_none_or(|e| e != "off") {
        v |= 0b10; // header only
    }
    // Quantization changes the READ path (which sidecar is loaded); folding
    // it in gives quantized sessions their own cache entries, so turning the
    // flag on never silently serves a session built without i8 sidecars.
    if std::env::var_os("SEMBLE_QUANT").is_none_or(|e| e != "off") {
        v |= 0b100;
    }
    v
}

/// Stable cache-key tag for a git URL source. Local paths key on their
/// canonical path; git URLs must key on the logical source (`url@ref`),
/// because the clone directory a given run indexes is an implementation
/// detail that would otherwise make every process build a fresh cache entry.
pub(crate) fn git_source_key(url: &str, ref_: Option<&str>) -> String {
    let ref_tag = ref_.unwrap_or("HEAD");
    format!("git:{url}@{ref_tag}")
}

/// Fixed clone root for git-URL sources: `<cache_dir>/clones/<hash>`.
/// A stable path (not pid-based) lets the incremental pipeline diff a
/// re-clone against the previous cache instead of rebuilding from scratch,
/// and lets clone cleanup ride the existing orphan sweep.
pub(crate) fn clone_dir(source_key: &str) -> PathBuf {
    let mut hasher = DefaultHasher::new();
    source_key.hash(&mut hasher);
    cache_dir()
        .join("clones")
        .join(format!("clone-{:016x}", hasher.finish()))
}

/// Clone or refresh a shallow clone of `url` (branch `ref_`) into `target`.
/// A pre-existing clone is refreshed in place via `git fetch` + `git reset`;
/// only a missing or broken clone pays a full network clone.
pub(crate) fn refresh_shallow_clone(
    url: &str,
    ref_: Option<&str>,
    target: &Path,
) -> std::io::Result<()> {
    let reset = |dir: &Path| -> std::io::Result<()> {
        // Shallow fetch of exactly one ref tip, then hard reset onto it:
        // reproducible content without full-history network cost.
        let mut fetch = Command::new("git");
        fetch
            .current_dir(dir)
            .args(["fetch", "--depth", "1", "--force", "origin"]);
        if let Some(r) = ref_ {
            fetch.arg(r);
        } else {
            fetch.arg("HEAD");
        }
        let status = fetch.status()?;
        if !status.success() {
            return Err(std::io::Error::other(format!(
                "git fetch failed with {status}"
            )));
        }
        let mut cmd = Command::new("git");
        cmd.current_dir(dir).args(["reset", "--hard", "FETCH_HEAD"]);
        let status = cmd.status()?;
        if !status.success() {
            return Err(std::io::Error::other(format!(
                "git reset failed with {status}"
            )));
        }
        Ok(())
    };

    if target.join(".git").exists() {
        reset(target)
    } else {
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        // Clone into a sibling temp dir then rename, so a crashed clone
        // never leaves a half-valid .git behind for the fast path to trust.
        let tmp = target.with_extension("tmp");
        let _ = fs::remove_dir_all(&tmp);
        let mut cmd = Command::new("git");
        cmd.args(["clone", "--depth", "1"]);
        if let Some(r) = ref_ {
            cmd.args(["--branch", r]);
        }
        cmd.args(["--", url, &tmp.to_string_lossy()]);
        let status = cmd.status()?;
        if !status.success() {
            let _ = fs::remove_dir_all(&tmp);
            return Err(std::io::Error::other(format!(
                "git clone failed for {url:?}"
            )));
        }
        let _ = fs::remove_dir_all(target);
        fs::rename(&tmp, target)?;
        Ok(())
    }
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

pub(crate) fn source_stamp(
    root: &Path,
    extensions: Option<&HashSet<String>>,
    ignore: Option<&HashSet<String>>,
    content_scope: crate::file_walker::ContentScope,
) -> Option<Vec<FileStamp>> {
    let files_vec = if extensions.is_some() {
        let exts = filter_extensions_scoped(extensions, content_scope);
        walk_files(root, &exts, ignore)
    } else {
        walk_files_scoped(root, content_scope, ignore)
    };
    // stat() per file is syscall-bound; parallelize it (82ms -> ~25ms on a
    // 17k-file repo). Sort afterwards keeps stamp order deterministic.
    let mut files: Vec<FileStamp> = files_vec
        .into_par_iter()
        .filter_map(|path| {
            let metadata = fs::metadata(&path).ok()?;
            let relative_path = path
                .strip_prefix(root)
                .ok()?
                .to_string_lossy()
                .replace('\\', "/");
            // Cold builds read every file for chunking anyway; the extra
            // sequential hash here is a few percent on parse-bound builds and
            // buys mtime-touch immunity for every later incremental check.
            // A missing/unreadable file keeps hashing optional rather than
            // dropping the stamp: the verifier treats None as backfill-needed.
            let content_hash = fs::read(&path).ok().map(|bytes| content_hash_128(&bytes));
            Some(FileStamp {
                relative_path,
                size: metadata.len(),
                modified_nanos: modified_nanos(&path)?,
                content_hash,
            })
        })
        .collect();
    files.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
    Some(files)
}

/// Re-verifies metadata-dirty files by content before any re-parse work.
///
/// A checkout/touch/rsync changes mtime for every file while leaving bytes
/// identical; treating those as modified re-chunks and re-encodes the whole
/// repo for nothing. For each entry in `diff.modified`, reads the file once,
/// blake3-hashes it, and keeps it dirty only when the hash differs from the
/// stamp (or the stamp predates hashing and gets its hash backfilled here).
///
/// Returns the backfill list `(relative_path, hash)` so the caller can patch
/// legacy stamps (hash `None`) in place; unchanged-behind-the-scenes files
/// are removed from `diff.modified` directly.
pub(crate) fn verify_dirty_by_content(
    root: &Path,
    old: &[FileStamp],
    diff: &mut crate::index::create::StampDiff,
) -> Vec<(String, [u8; 16])> {
    use std::collections::HashMap;

    if diff.modified.is_empty() {
        return Vec::new();
    }
    let old_by_path: HashMap<&str, Option<[u8; 16]>> = old
        .iter()
        .map(|s| (s.relative_path.as_str(), s.content_hash))
        .collect();

    // Parallel read+hash of the metadata-dirty set only; clean files are
    // never touched. Batch-size mirrors source_stamp's stat pattern.
    let batch = (diff.modified.len() / rayon::current_num_threads().max(1)).clamp(64, 8192);
    let verified: Vec<(&String, Option<[u8; 16]>)> = diff
        .modified
        .par_chunks(batch)
        .map(|chunk| {
            chunk
                .iter()
                .map(|path| {
                    let hash = fs::read(root.join(path))
                        .ok()
                        .map(|bytes| content_hash_128(&bytes));
                    (path, hash)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .collect();

    let mut backfilled = Vec::new();
    let mut still_dirty = Vec::with_capacity(diff.modified.len());
    for (path, hash) in verified {
        let old_hash = old_by_path.get(path.as_str()).copied().flatten();
        match (old_hash, hash) {
            // Same hash: mtime-only touch, downgrade to clean.
            (Some(old), Some(new)) if old == new => {}
            // Legacy stamp without a stored hash: backfill the freshly
            // computed hash; the file stays dirty this round because we
            // cannot prove its content matches the indexed one.
            (None, Some(new)) => {
                backfilled.push((path.clone(), new));
                still_dirty.push(path.clone());
            }
            // Unreadable now (deleted between walk and verify): keep dirty,
            // the refresh path handles it like a modified file.
            (_, None) => still_dirty.push(path.clone()),
            // Content actually changed.
            (Some(_), Some(_)) => still_dirty.push(path.clone()),
        }
    }
    diff.modified = still_dirty;
    backfilled
}

pub(crate) fn cache_dir() -> PathBuf {
    if let Some(path) = std::env::var_os("SEMBLE_RS_CACHE_LOCATION") {
        return PathBuf::from(path);
    }
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("semble_rs")
}

pub(crate) fn cache_path(root: &Path, model_id: &str, content_scope: &str) -> PathBuf {
    let mut hasher = DefaultHasher::new();
    root.to_string_lossy().hash(&mut hasher);
    model_id.hash(&mut hasher);
    content_scope.hash(&mut hasher);
    // Chunk-shape knobs change index content but not file stamps; folding them
    // into the key prevents a stale same-version cache from silently serving
    // chunks built under different merge/window settings (bit us repeatedly
    // during tuning). Unknown/absent values hash as empty strings.
    for key in [
        "SEMBLE_MERGE",
        "SEMBLE_MERGE_BUDGET",
        "SEMBLE_WINDOW",
        "SEMBLE_WINDOW_CHARS",
    ] {
        std::env::var(key).unwrap_or_default().hash(&mut hasher);
    }
    // Embedding-input shape (minify/header) also changes index content without
    // touching file stamps; folding the version into the key keeps cached rows
    // from a prior shape from being served under the new shape.
    embed_input_version().hash(&mut hasher);
    cache_dir().join(format!("index-{:016x}.bin", hasher.finish()))
}

pub(crate) fn load(path: &Path) -> Option<CachedIndex> {
    if let Ok(bytes) = fs::read(path) {
        if let Ok(payload) = bincode::deserialize::<CachedIndex>(&bytes) {
            return Some(payload);
        }
    }
    // Legacy JSON payload from a pre-bincode build: read it once so the first
    // run after upgrade persists a fresh .bin instead of rebuilding.
    let legacy = path.with_extension("json");
    let bytes = fs::read(legacy).ok()?;
    serde_json::from_slice(&bytes).ok()
}

pub(crate) fn save(path: &Path, index: &CachedIndex) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let temp = path.with_extension("bin.tmp");
    let file = fs::File::create(&temp)?;
    let mut writer = std::io::BufWriter::new(file);
    bincode::serialize_into(&mut writer, index)?;
    use std::io::Write as _;
    writer.flush()?;
    fs::rename(temp, path)?;
    Ok(())
}

/// Embeddings live in a raw little-endian f32 sidecar next to the JSON cache:
/// text float serialization dominated warm-start latency on large repos.
pub(crate) fn embeddings_sidecar_path(path: &Path) -> PathBuf {
    path.with_extension("embeddings.f32le")
}

pub(crate) fn bm25_sidecar_path(path: &Path) -> PathBuf {
    path.with_extension("bm25.bin")
}

/// Path-document vectors (see `PathSemanticIndex`): self-describing header
/// (n + dim), written on cold builds and warm-sidecar misses.
pub(crate) fn pathdocs_sidecar_path(path: &Path) -> PathBuf {
    path.with_extension("pathdocs.f32le")
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct CacheEntryMeta {
    pub root: String,
}

pub(crate) fn meta_path(path: &Path) -> PathBuf {
    path.with_extension("meta.json")
}

pub(crate) fn write_meta(cache_path: &Path, root: &str) {
    let meta = CacheEntryMeta {
        root: root.to_string(),
    };
    if let Ok(bytes) = serde_json::to_vec(&meta) {
        let _ = fs::write(meta_path(cache_path), bytes);
    }
}

/// Remove cache entries whose source repository no longer exists on disk.
/// Returns the number of entries removed. Reads only the tiny .meta.json
/// sidecars, never the full payloads, so a scan is cheap even with many
/// large indexes.
pub(crate) fn cleanup_orphans(cache_dir: &Path) -> usize {
    use std::collections::HashMap;
    use std::time::SystemTime;

    let mut removed = 0usize;
    let Ok(entries) = fs::read_dir(cache_dir) else {
        return 0;
    };
    // First pass: collect payload candidates (index-*.bin minus bm25
    // sidecars - those belong to a payload and are only removed alongside
    // it; treating them as standalone candidates relied on the "no meta →
    // keep" branch, which was coincidence, not design).
    let mut payloads: Vec<(PathBuf, Option<String>)> = Vec::new(); // (bin path, root)
    for entry in entries.flatten() {
        let path = entry.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !name.starts_with("index-") || !name.ends_with(".bin") || name.ends_with(".bm25.bin") {
            continue;
        }
        let root = fs::read_to_string(path.with_extension("meta.json"))
            .ok()
            .and_then(|bytes| serde_json::from_str::<CacheEntryMeta>(&bytes).ok())
            .map(|meta| meta.root);
        payloads.push((path, root));
    }

    // Second pass: same-root pruning. Model upgrades, scope switches, and
    // embed-input changes all mint a new cache key; the old keys' roots
    // still exist, so the orphan check below never reclaims them. Keep only
    // the newest payload per root (payload mtime is authoritative - meta is
    // written atomically alongside it).
    let mut newest_by_root: HashMap<String, (SystemTime, PathBuf)> = HashMap::new();
    for (path, root) in &payloads {
        let Some(root) = root else { continue };
        let mtime = fs::metadata(path)
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        match newest_by_root.get(root.as_str()) {
            Some((t, p)) if *t >= mtime => {}
            _ => {
                newest_by_root.insert(root.clone(), (mtime, path.clone()));
            }
        }
    }

    for (path, root) in payloads {
        let meta_file = path.with_extension("meta.json");
        let superseded = match &root {
            Some(r) => newest_by_root
                .get(r.as_str())
                .is_some_and(|(_, newest)| newest != &path),
            None => false,
        };
        let orphaned = match &root {
            Some(r) => !std::path::Path::new(r).is_dir(),
            None => false,
        };
        if superseded || orphaned {
            let _ = fs::remove_file(&path);
            let _ = fs::remove_file(path.with_extension("embeddings.f32le"));
            let _ = fs::remove_file(path.with_extension("bm25.bin"));
            let _ = fs::remove_file(&meta_file);
            removed += 1;
        }
    }
    removed + cleanup_orphan_clones(cache_dir)
}

/// Remove clone directories whose owning cache entry is gone (or whose
/// root no longer exists). Clone dirs live under `<cache_dir>/clones/` and
/// are named `clone-<hash>`; a clone is an orphan when no live cache entry
/// still references its source key — approximated by checking whether the
/// corresponding `clone-<hash>.live` marker exists next to the cache root.
pub(crate) fn cleanup_orphan_clones(cache_dir: &Path) -> usize {
    let clones_root = cache_dir.join("clones");
    let Ok(entries) = fs::read_dir(&clones_root) else {
        return 0;
    };
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !name.starts_with("clone-") || path.with_extension("live").exists() {
            continue;
        }
        let _ = fs::remove_dir_all(&path);
        removed += 1;
    }
    removed
}

/// Mark a clone dir as live for this cache entry. The `.live` sidecar is
/// touched on every warm/refresh path so the orphan sweep (which runs at
/// most once per 6h) only reclaims clones whose cache entry was deleted.
pub(crate) fn mark_clone_live(clone: &Path) {
    let _ = fs::write(clone.with_extension("live"), b"");
}

/// Lazy throttle: run orphan cleanup at most once every 6 hours per user.
/// Called from startup paths where a few extra milliseconds are invisible.
pub(crate) fn cleanup_orphans_lazy() -> usize {
    let marker = cache_dir().join(".last_cleanup");
    let fresh = fs::metadata(&marker)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|modified| modified.elapsed().ok())
        .is_some_and(|elapsed| elapsed.as_secs() < 6 * 3600);
    if fresh {
        return 0;
    }
    let _ = fs::write(&marker, b"");
    cleanup_orphans(&cache_dir())
}

pub(crate) fn save_embeddings_raw_flat(path: &Path, values: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let temp = path.with_extension("f32le.tmp");
    fs::write(&temp, bytes)?;
    fs::rename(temp, path)?;
    Ok(())
}

pub(crate) fn load_embeddings_raw(path: &Path, count: usize, dim: usize) -> Option<Vec<f32>> {
    if count == 0 || dim == 0 || count % dim != 0 {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    if bytes.len() != count * 4 {
        return None;
    }
    Some(crate::encoder::f32_vec_from_le_bytes(bytes, count))
}

/// Quantized (int8) embedding sidecar paths.
pub(crate) fn i8_sidecar_path(path: &Path) -> PathBuf {
    path.with_extension("embeddings.i8")
}

pub(crate) fn i8_scale_path(path: &Path) -> PathBuf {
    path.with_extension("embeddings.i8scale")
}

/// Writes an int8-quantized copy of the embedding matrix alongside the f32
/// sidecar: per-dim scale (max |v| over the column, / 127) in an f32le meta
/// file, then one byte per element (`v / scale`, clamped to i8 range).
/// The f32 sidecar stays authoritative - quantization is additive, never
/// destructive.
pub(crate) fn save_embeddings_i8(
    f32_sidecar: &Path,
    values: &[f32],
    count: usize,
    dim: usize,
) -> Result<()> {
    use anyhow::bail;
    if count == 0 || dim == 0 || count % dim != 0 || values.len() != count {
        bail!("invalid embedding shape for i8 quantization");
    }
    let rows = count / dim;
    let mut scales = vec![f32::MIN; dim];
    for row in 0..rows {
        let base = row * dim;
        for d in 0..dim {
            let a = values[base + d].abs();
            if a > scales[d] {
                scales[d] = a;
            }
        }
    }
    for s in scales.iter_mut() {
        if *s < f32::EPSILON {
            *s = 1.0; // all-zero column: scale irrelevant, avoid div-by-zero
        } else {
            *s /= 127.0;
        }
    }
    let mut bytes = Vec::with_capacity(count);
    for row in 0..rows {
        let base = row * dim;
        for d in 0..dim {
            let q = (values[base + d] / scales[d]).round().clamp(-127.0, 127.0) as i8;
            bytes.push(q as u8);
        }
    }
    let scale_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    if let Some(parent) = f32_sidecar.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_i8 = f32_sidecar.with_extension("i8.tmp");
    fs::write(&tmp_i8, bytes)?;
    fs::rename(&tmp_i8, i8_sidecar_path(f32_sidecar))?;
    let tmp_scale = f32_sidecar.with_extension("i8scale.tmp");
    fs::write(&tmp_scale, scale_bytes)?;
    fs::rename(&tmp_scale, i8_scale_path(f32_sidecar))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::file_walker::ContentScope;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn cache_round_trip_preserves_source_stamp() {
        let path = std::env::temp_dir().join(format!(
            "semble-cache-test-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock before epoch")
                .as_nanos()
        ));
        fs::create_dir_all(&path).expect("create temp root");
        fs::write(path.join("main.rs"), "fn main() {}\n").expect("write source");
        let stamp = source_stamp(&path, None, None, crate::file_walker::ContentScope::Code)
            .expect("capture stamp");
        let payload = CachedIndex {
            version: CACHE_VERSION,
            model_id: "test".into(),
            root_path: String::new(),
            cjk_expansion: Vec::new(),
            content_scope: "code".into(),
            files: stamp.clone(),
            chunks: Vec::new(),
            embedding_count: 0,
            embedding_dim: 0,
            embed_input_ver: 0,
            graph: DependencyGraph::new(),
        };
        let cache = path.join("cache.json");
        save(&cache, &payload).expect("save cache");
        let loaded = load(&cache).expect("load cache");
        assert_eq!(loaded.files, stamp);

        fs::write(
            path.join("main.rs"),
            "fn main() { println!(\"changed\"); }\n",
        )
        .expect("modify source");
        let changed = source_stamp(&path, None, None, crate::file_walker::ContentScope::Code)
            .expect("capture changed stamp");
        assert_ne!(changed, stamp, "modified source must invalidate the cache");

        fs::write(path.join("extra.rs"), "fn extra() {}\n").expect("add source");
        let added = source_stamp(&path, None, None, crate::file_walker::ContentScope::Code)
            .expect("capture added stamp");
        assert_ne!(added, changed, "added source must invalidate the cache");
        fs::remove_file(path.join("extra.rs")).expect("remove source");
        let removed = source_stamp(&path, None, None, crate::file_walker::ContentScope::Code)
            .expect("capture removed stamp");
        assert_eq!(
            removed, changed,
            "removing the added source restores the stamp"
        );
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn embeddings_sidecar_round_trip() {
        let path = std::env::temp_dir().join(format!(
            "semble-emb-test-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock before epoch")
                .as_nanos()
        ));
        let values: Vec<f32> = vec![0.5, -1.25, 2.0, 1.0, 0.0, -0.75];
        save_embeddings_raw_flat(&path, &values).expect("save sidecar");
        let loaded = load_embeddings_raw(&path, values.len(), 3).expect("load sidecar");
        assert_eq!(loaded, values);
        // Truncated or oversized sidecars must be rejected, not silently used.
        assert!(load_embeddings_raw(&path, values.len() + 1, 3).is_none());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn i8_sidecar_round_trip_preserves_direction() {
        // 3 rows x 4 dims with varied magnitudes per column.
        let dim = 4;
        let values: Vec<f32> = vec![
            0.5, -1.0, 0.25, 2.0, // row 0
            -0.125, 0.75, 1.5, -0.5, // row 1
            0.0, 0.0, 0.0, 0.0, // row 2 (zero row: benign)
        ];
        let path = std::env::temp_dir().join(format!(
            "semble-i8-test-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        save_embeddings_i8(&path, &values, values.len(), dim).expect("save i8");
        let i8_bytes = fs::read(i8_sidecar_path(&path)).expect("read i8");
        let scales_raw = fs::read(i8_scale_path(&path)).expect("read scale");
        assert_eq!(i8_bytes.len(), values.len());
        let scales: Vec<f32> = scales_raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(scales.len(), dim);
        // Dequantize and check cosine similarity vs the originals.
        for row in 0..3 {
            let orig_norm: f32 = values[row * dim..(row + 1) * dim].iter().map(|v| v * v).sum::<f32>().sqrt();
            if orig_norm == 0.0 {
                continue; // zero row has no direction to compare
            }
            let mut dot = 0.0;
            let mut na = 0.0;
            let mut nb = 0.0;
            for d in 0..dim {
                let orig = values[row * dim + d];
                let deq = i8_bytes[row * dim + d] as i8 as f32 * scales[d];
                dot += orig * deq;
                na += orig * orig;
                nb += deq * deq;
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(cos > 0.999, "row {row} cosine {cos}");
        }
        let _ = fs::remove_file(i8_sidecar_path(&path));
        let _ = fs::remove_file(i8_scale_path(&path));
        let _ = fs::remove_file(path);
    }

    fn one_file_repo(tag: &str) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join(tag);
        fs::create_dir_all(&root).expect("mkdir");
        fs::write(root.join("main.rs"), "fn main() { println!(\"v1\"); }\n").expect("write source");
        (dir, root)
    }

    fn diff_of(old: &[FileStamp], new: &[FileStamp]) -> crate::index::create::StampDiff {
        crate::index::create::diff_file_stamps(old, new)
    }

    #[test]
    fn touch_only_change_is_absorbed_by_content_verify() {
        let (_guard, root) = one_file_repo("touch-noise");
        let old_stamp = source_stamp(&root, None, None, ContentScope::Code).expect("stamp v1");
        assert!(
            old_stamp[0].content_hash.is_some(),
            "cold stamp carries hash"
        );

        // Rewrite the same bytes (content unchanged); force a new mtime by
        // setting it explicitly into the past->future is unnecessary: the
        // rewrite changes mtime nanos on any real filesystem.
        fs::write(root.join("main.rs"), "fn main() { println!(\"v1\"); }\n")
            .expect("rewrite same bytes");
        let new_stamp = source_stamp(&root, None, None, ContentScope::Code).expect("stamp v2");

        let mut diff = diff_of(&old_stamp, &new_stamp);
        // Size is identical and mtime may or may not have shifted in nanos;
        // force the metadata-dirty path to exercise the verifier regardless.
        diff.modified = vec!["main.rs".to_string()];
        let backfill = verify_dirty_by_content(&root, &old_stamp, &mut diff);
        assert!(backfill.is_empty(), "no legacy stamps here");
        assert!(
            diff.modified.is_empty(),
            "same content must downgrade to clean"
        );
    }

    #[test]
    fn real_content_change_stays_dirty() {
        let (_guard, root) = one_file_repo("real-change");
        let old_stamp = source_stamp(&root, None, None, ContentScope::Code).expect("stamp v1");

        fs::write(root.join("main.rs"), "fn main() { println!(\"v2\"); }\n")
            .expect("rewrite changed bytes");
        let new_stamp = source_stamp(&root, None, None, ContentScope::Code).expect("stamp v2");

        let mut diff = diff_of(&old_stamp, &new_stamp);
        diff.modified = vec!["main.rs".to_string()];
        let backfill = verify_dirty_by_content(&root, &old_stamp, &mut diff);
        assert!(backfill.is_empty());
        assert_eq!(diff.modified, vec!["main.rs".to_string()]);
    }

    #[test]
    fn legacy_stamp_without_hash_backfills_and_stays_dirty_once() {
        let (_guard, root) = one_file_repo("legacy-backfill");
        let mut old_stamp = source_stamp(&root, None, None, ContentScope::Code).expect("stamp");
        // Simulate a pre-v12 stamp: no stored hash.
        old_stamp[0].content_hash = None;

        let mut diff = crate::index::create::StampDiff {
            removed: vec![],
            modified: vec!["main.rs".to_string()],
            added: vec![],
        };
        let backfill = verify_dirty_by_content(&root, &old_stamp, &mut diff);
        assert_eq!(backfill.len(), 1, "legacy stamp gets one backfill");
        assert_eq!(backfill[0].0, "main.rs");
        assert!(diff.modified.len() == 1, "stays dirty for this round");

        // After backfill, a second verify with the same bytes downgrades.
        let patched = FileStamp {
            relative_path: old_stamp[0].relative_path.clone(),
            size: old_stamp[0].size,
            modified_nanos: old_stamp[0].modified_nanos,
            content_hash: Some(backfill[0].1),
        };
        let mut diff2 = crate::index::create::StampDiff {
            removed: vec![],
            modified: vec!["main.rs".to_string()],
            added: vec![],
        };
        let backfill2 = verify_dirty_by_content(&root, &[patched], &mut diff2);
        assert!(backfill2.is_empty());
        assert!(diff2.modified.is_empty());
    }

    #[test]
    fn source_stamp_round_trip_preserves_hash_through_bincode() {
        let (_guard, root) = one_file_repo("hash-persist");
        let stamp = source_stamp(&root, None, None, ContentScope::Code).expect("stamp");
        let bytes = bincode::serialize(&stamp).expect("serialize");
        let decoded: Vec<FileStamp> = bincode::deserialize(&bytes).expect("deserialize");
        assert_eq!(decoded, stamp);
        assert_eq!(decoded[0].content_hash, stamp[0].content_hash);
    }

    #[test]
    fn orphan_clone_without_live_marker_is_reclaimed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let clones = dir.path().join("clones");
        let live = clones.join("clone-aaaa");
        let dead = clones.join("clone-bbbb");
        fs::create_dir_all(live.join("src")).expect("mkdir live");
        fs::create_dir_all(dead.join("src")).expect("mkdir dead");
        fs::write(live.with_extension("live"), b"").expect("mark live");

        let removed = cleanup_orphan_clones(dir.path());
        assert_eq!(removed, 1);
        assert!(live.exists(), "live clone survives");
        assert!(!dead.exists(), "dead clone reclaimed");
    }

    #[test]
    fn git_source_key_distinguishes_url_and_ref() {
        let base = git_source_key("https://example.com/r.git", None);
        let branched = git_source_key("https://example.com/r.git", Some("dev"));
        assert_eq!(base, "git:https://example.com/r.git@HEAD");
        assert_eq!(branched, "git:https://example.com/r.git@dev");
        assert_ne!(base, branched);
    }

    /// Seeds one cache entry: payload bin + meta + sidecars.
    fn seed_entry(cache_dir: &Path, hash: &str, root: &str) -> PathBuf {
        let bin = cache_dir.join(format!("index-{hash}.bin"));
        fs::write(&bin, b"payload").expect("write payload");
        fs::write(
            bin.with_extension("meta.json"),
            serde_json::json!({ "root": root }).to_string(),
        )
        .expect("write meta");
        fs::write(bin.with_extension("embeddings.f32le"), b"emb").expect("write emb");
        fs::write(
            cache_dir.join(format!("index-{hash}.bm25.bin")),
            b"bm25",
        )
        .expect("write bm25");
        bin
    }

    #[test]
    fn superseded_same_root_entry_is_pruned_newest_kept() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache = dir.path();
        // Root must exist (orphan check runs first); a nested temp dir works.
        let repo_root = cache.join("repo");
        fs::create_dir_all(&repo_root).expect("mkdir repo");
        let root_str = repo_root.to_string_lossy().to_string();
        let old = seed_entry(cache, "aaaaaaaaaaaaaaaa", &root_str);
        let new = seed_entry(cache, "bbbbbbbbbbbbbbbb", &root_str);
        // Ensure distinct mtimes (same-second writes would tie).
        let new_time = std::time::SystemTime::now() + std::time::Duration::from_secs(2);
        let f = fs::File::options().write(true).open(&new).expect("open");
        f.set_modified(new_time).expect("set mtime");
        drop(f);

        let removed = cleanup_orphans(cache);
        assert_eq!(removed, 1, "superseded entry removed");
        assert!(!old.exists(), "old payload pruned");
        assert!(!old.with_extension("embeddings.f32le").exists());
        assert!(!cache.join("index-aaaaaaaaaaaaaaaa.bm25.bin").exists());
        assert!(!old.with_extension("meta.json").exists());
        assert!(new.exists(), "newest payload kept");
        assert!(new.with_extension("embeddings.f32le").exists());
    }

    #[test]
    fn single_entry_root_is_untouched() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache = dir.path();
        let repo_root = cache.join("repo");
        fs::create_dir_all(&repo_root).expect("mkdir repo");
        let only = seed_entry(cache, "cccccccccccccccc", &repo_root.to_string_lossy());
        let removed = cleanup_orphans(cache);
        assert_eq!(removed, 0);
        assert!(only.exists());
    }

    #[test]
    fn bm25_sidecar_is_not_treated_as_standalone_candidate() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache = dir.path();
        let repo_root = cache.join("repo");
        fs::create_dir_all(&repo_root).expect("mkdir repo");
        let bin = seed_entry(cache, "dddddddddddddddd", &repo_root.to_string_lossy());
        // A stray bm25 sidecar whose payload was already deleted: the sweep
        // must not treat it as an orphan payload candidate (no meta), and
        // must not panic. It lingers only until its payload's cleanup runs;
        // here the payload exists so nothing is removed.
        let before = cleanup_orphans(cache);
        assert_eq!(before, 0);
        assert!(bin.exists());
        assert!(cache.join("index-dddddddddddddddd.bm25.bin").exists());
    }
}
