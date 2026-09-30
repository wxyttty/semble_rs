pub mod bm25;
pub mod chunking;
pub mod classifier;
pub mod cochange;
pub mod digest;
pub mod encoder;
pub mod file_walker;
pub mod filter;
pub mod graph;
pub mod index;
pub mod mcp;
pub mod outline;
pub mod plan;
pub mod ranking;
pub mod scope;
pub mod search;
pub mod stats;
pub mod telemetry;
pub mod tokens;
pub mod tree;
pub mod types;
pub mod utils;

/// Peak RSS of this process from inside (getrusage RUSAGE_SELF) - the only
/// memory number that cannot be misattributed by a wrapper process. macOS
/// reports bytes, Linux reports KiB; both normalized to MB.
pub fn peak_rss_mb() -> f64 {
    let mut usage = std::mem::MaybeUninit::uninit();
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    if rc != 0 {
        return 0.0;
    }
    let maxrss = unsafe { usage.assume_init() }.ru_maxrss as f64;
    #[cfg(target_os = "macos")]
    {
        maxrss / (1024.0 * 1024.0)
    }
    #[cfg(not(target_os = "macos"))]
    {
        maxrss / 1024.0
    }
}

pub use graph::{DependencyGraph, render_dep_tree};
pub use index::SembleIndex;
pub use types::{Chunk, IndexStats, SearchResult};
pub mod rerank;
