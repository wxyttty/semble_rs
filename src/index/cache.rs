use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::file_walker::{filter_extensions, walk_files};
use crate::graph::DependencyGraph;
use crate::types::Chunk;

pub(crate) const CACHE_VERSION: u32 = 1;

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
    pub include_text_files: bool,
    pub files: Vec<FileStamp>,
    pub chunks: Vec<Chunk>,
    pub embeddings: Vec<Vec<f32>>,
    pub graph: DependencyGraph,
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
    include_text_files: bool,
) -> Option<Vec<FileStamp>> {
    let exts = filter_extensions(extensions, include_text_files);
    let mut files = walk_files(root, &exts, ignore)
        .into_iter()
        .filter_map(|path| {
            let metadata = path.metadata().ok()?;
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
        .collect::<Vec<_>>();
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

pub(crate) fn cache_path(root: &Path, model_id: &str, include_text_files: bool) -> PathBuf {
    let mut hasher = DefaultHasher::new();
    root.to_string_lossy().hash(&mut hasher);
    model_id.hash(&mut hasher);
    include_text_files.hash(&mut hasher);
    cache_dir().join(format!("index-{:016x}.json", hasher.finish()))
}

pub(crate) fn load(path: &Path) -> Option<CachedIndex> {
    let bytes = fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

pub(crate) fn save(path: &Path, index: &CachedIndex) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let temp = path.with_extension("json.tmp");
    let encoded = serde_json::to_vec(index)?;
    fs::write(&temp, encoded)?;
    fs::rename(temp, path)?;
    Ok(())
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
        let stamp = source_stamp(&path, None, None, false).expect("capture stamp");
        let payload = CachedIndex {
            version: CACHE_VERSION,
            model_id: "test".into(),
            include_text_files: false,
            files: stamp.clone(),
            chunks: Vec::new(),
            embeddings: Vec::new(),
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
        let changed = source_stamp(&path, None, None, false).expect("capture changed stamp");
        assert_ne!(changed, stamp, "modified source must invalidate the cache");

        fs::write(path.join("extra.rs"), "fn extra() {}\n").expect("add source");
        let added = source_stamp(&path, None, None, false).expect("capture added stamp");
        assert_ne!(added, changed, "added source must invalidate the cache");
        fs::remove_file(path.join("extra.rs")).expect("remove source");
        let removed = source_stamp(&path, None, None, false).expect("capture removed stamp");
        assert_eq!(
            removed, changed,
            "removing the added source restores the stamp"
        );
        let _ = fs::remove_dir_all(path);
    }
}
