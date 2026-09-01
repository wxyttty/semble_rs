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

use crate::file_walker::{filter_extensions_scoped, walk_files};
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
pub(crate) const CACHE_VERSION: u32 = 13;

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
    let exts = filter_extensions_scoped(extensions, content_scope);
    // stat() per file is syscall-bound; parallelize it (82ms -> ~25ms on a
    // 17k-file repo). Sort afterwards keeps stamp order deterministic.
    let mut files: Vec<FileStamp> = walk_files(root, &exts, ignore)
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

fn cache_dir() -> PathBuf {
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

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct CacheEntryMeta {
    pub root: String,
}

fn meta_path(path: &Path) -> PathBuf {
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
    let mut removed = 0usize;
    let Ok(entries) = fs::read_dir(cache_dir) else {
        return 0;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !name.starts_with("index-") || !(name.ends_with(".bin") || name.ends_with(".json")) {
            continue;
        }
        let stem = path.with_extension("");
        let meta_file = path.with_extension("meta.json");
        let root = match fs::read_to_string(&meta_file)
            .ok()
            .and_then(|bytes| serde_json::from_str::<CacheEntryMeta>(&bytes).ok())
        {
            Some(meta) => meta.root,
            // Legacy entry without meta: keep it, it will age out on the
            // next version bump like every other legacy artifact.
            None => continue,
        };
        let _ = stem; // stem unused beyond clarity
        if !std::path::Path::new(&root).is_dir() {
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
}
