use std::collections::hash_map::DefaultHasher;
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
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
pub(crate) const CACHE_VERSION: u32 = 10;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct FileStamp {
    pub relative_path: String,
    pub size: u64,
    pub modified_nanos: u128,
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
    pub graph: DependencyGraph,
    /// Corpus-mined mapping: CJK bigram -> Latin code tokens seen in the same
    /// chunk, strongest first. Empty for repositories without CJK comments.
    #[serde(default)]
    pub cjk_expansion: Vec<(String, Vec<String>)>,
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
            Some(FileStamp {
                relative_path,
                size: metadata.len(),
                modified_nanos: modified_nanos(&path)?,
            })
        })
        .collect();
    files.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
    Some(files)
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
    for key in ["SEMBLE_MERGE", "SEMBLE_MERGE_BUDGET", "SEMBLE_WINDOW", "SEMBLE_WINDOW_CHARS"] {
        std::env::var(key).unwrap_or_default().hash(&mut hasher);
    }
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
    let meta = CacheEntryMeta { root: root.to_string() };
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
    removed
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
    Some(
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let stamp = source_stamp(&path, None, None, crate::file_walker::ContentScope::Code).expect("capture stamp");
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
        let changed = source_stamp(&path, None, None, crate::file_walker::ContentScope::Code).expect("capture changed stamp");
        assert_ne!(changed, stamp, "modified source must invalidate the cache");

        fs::write(path.join("extra.rs"), "fn extra() {}\n").expect("add source");
        let added = source_stamp(&path, None, None, crate::file_walker::ContentScope::Code).expect("capture added stamp");
        assert_ne!(added, changed, "added source must invalidate the cache");
        fs::remove_file(path.join("extra.rs")).expect("remove source");
        let removed = source_stamp(&path, None, None, crate::file_walker::ContentScope::Code).expect("capture removed stamp");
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
}
