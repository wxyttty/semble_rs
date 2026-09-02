use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::Utc;
use serde::Serialize;

use crate::types::SearchResult;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Serialize)]
struct SearchRecord<'a> {
    kind: &'static str,
    id: String,
    #[serde(default)]
    session: String,
    ts: String,
    source: &'a str,
    repo: &'a str,
    query: &'a str,
    top_k: usize,
    elapsed_ms: u128,
    results: Vec<ResultRecord<'a>>,
}

#[derive(Debug, Serialize)]
struct ResultRecord<'a> {
    file_path: &'a str,
    start_line: usize,
    end_line: usize,
    score: f64,
}

#[derive(Debug, Serialize)]
struct FeedbackRecord<'a> {
    #[serde(default)]
    session: String,
    kind: &'static str,
    ts: String,
    record_id: &'a str,
    rating: i8,
    note: Option<&'a str>,
}

/// Adoption-proxy event: a non-search tool call exposes which files the agent
/// reached for *after* a search. `record_search` cannot know at write time
/// whether its result is later used, so adoption is captured as a forward event
/// and joined offline: a prior search is "adopted" when a later touch's
/// `files`/`anchor` intersects its top files. `anchor` is the explicit
/// file_path argument (find_related/deps/impact) or symbol (navigate) the agent
/// supplied - the strongest adoption signal (it names a prior result directly).
#[derive(Debug, Serialize)]
struct TouchRecord<'a> {
    kind: &'static str,
    id: String,
    #[serde(default)]
    session: String,
    ts: String,
    source: &'a str,
    repo: &'a str,
    tool: &'a str,
    anchor: Option<&'a str>,
    files: Vec<&'a str>,
}

static TELEMETRY_SESSION: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Tag every record written by this process with one session id, so
/// multi-round search chains from one agent session can be analyzed as a unit.
pub fn set_telemetry_session(session: &str) {
    let _ = TELEMETRY_SESSION.set(session.to_string());
}

fn telemetry_session() -> String {
    TELEMETRY_SESSION.get().cloned().unwrap_or_else(|| "default".into())
}

fn telemetry_path() -> PathBuf {
    if let Ok(path) = std::env::var("SEMBLE_TELEMETRY_PATH") {
        return PathBuf::from(path);
    }
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(".semble")
        .join("telemetry.jsonl")
}

fn enabled() -> bool {
    std::env::var("SEMBLE_TELEMETRY")
        .map(|value| {
            !matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off"
            )
        })
        .unwrap_or(true)
}

fn append_json<T: Serialize>(record: &T) -> anyhow::Result<()> {
    if !enabled() {
        return Ok(());
    }
    let path = telemetry_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    // Serialize to one buffer and issue a SINGLE write_all. serde_json's
    // to_writer performs many small writes, and `to_writer` + a separate
    // newline is non-atomic across processes: concurrent MCP servers / cli
    // appends interleave and corrupt records (observed: ~2% doubled-char
    // lines under parallel bench). O_APPEND makes one write atomic up to a
    // pipe-buffer-ish size; large top-k records may still split, but the
    // analyzer is tolerant of a dropped line and we never splice two
    // records into one again.
    let mut buf = serde_json::to_vec(record)?;
    buf.push(b'\n');
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    file.write_all(&buf)?;
    Ok(())
}

/// Record a search request and return its id for later relevance feedback.
pub fn record_search(
    source: &str,
    repo: &str,
    query: &str,
    top_k: usize,
    elapsed_ms: u128,
    results: &[SearchResult],
) -> Option<String> {
    let id = format!(
        "{}-{}",
        Utc::now().timestamp_millis(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    );
    let record = SearchRecord {
        kind: "search",
        id: id.clone(),
        session: telemetry_session(),
        ts: Utc::now().to_rfc3339(),
        source,
        repo,
        query,
        top_k,
        elapsed_ms,
        results: results
            .iter()
            .map(|result| ResultRecord {
                file_path: result.chunk.file_path.as_str(),
                start_line: result.chunk.start_line,
                end_line: result.chunk.end_line,
                score: result.score,
            })
            .collect(),
    };
    append_json(&record).ok().map(|_| id)
}

/// Append an agent/user relevance judgement for a prior search record.
pub fn record_feedback(record_id: &str, rating: i8, note: Option<&str>) -> anyhow::Result<()> {
    if !(0..=5).contains(&rating) {
        anyhow::bail!("rating must be between 0 and 5");
    }
    append_json(&FeedbackRecord {
        kind: "feedback",
        session: telemetry_session(),
        ts: Utc::now().to_rfc3339(),
        record_id,
        rating,
        note,
    })
}

/// Append an adoption-proxy touch event for a non-search tool call. Dedups
/// `files` (a call returning 20 chunks of 3 files is 3 touched files, not 20)
/// and returns the event id so a caller can link it to a search record_id.
pub fn record_touch(
    source: &str,
    repo: &str,
    tool: &str,
    anchor: Option<&str>,
    files: &[&str],
) -> Option<String> {
    if !enabled() {
        return None;
    }
    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut unique_files: Vec<&str> = Vec::new();
    for f in files {
        if seen.insert(*f) {
            unique_files.push(*f);
        }
    }
    let id = format!(
        "touch-{}-{}",
        Utc::now().timestamp_millis(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    );
    let record = TouchRecord {
        kind: "touch",
        id: id.clone(),
        session: telemetry_session(),
        ts: Utc::now().to_rfc3339(),
        source,
        repo,
        tool,
        anchor,
        files: unique_files,
    };
    append_json(&record).ok().map(|_| id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, OnceLock};

    static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    #[test]
    fn touch_event_dedups_files_and_records_anchor() {
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        let path = std::env::temp_dir().join(format!(
            "semble-telemetry-touch-{}-{}.jsonl",
            std::process::id(),
            NEXT_ID.load(Ordering::Relaxed)
        ));
        let prev_path = std::env::var_os("SEMBLE_TELEMETRY_PATH");
        let prev_en = std::env::var_os("SEMBLE_TELEMETRY");
        std::env::set_var("SEMBLE_TELEMETRY_PATH", &path);
        std::env::remove_var("SEMBLE_TELEMETRY");

        let id = record_touch(
            "mcp",
            "/repo",
            "impact",
            Some("src/a.rs"),
            &["src/a.rs", "src/b.rs", "src/a.rs"],
        );
        assert!(id.is_some(), "record_touch returns an event id");
        let line = fs::read_to_string(&path).expect("read touch");
        let value: serde_json::Value = serde_json::from_str(line.trim()).expect("valid JSON");
        assert_eq!(value["kind"], "touch");
        assert_eq!(value["tool"], "impact");
        assert_eq!(value["anchor"], "src/a.rs");
        // de-dup: 3 inputs with a repeat -> 2 unique files
        assert_eq!(value["files"].as_array().unwrap().len(), 2);

        match prev_path {
            Some(v) => std::env::set_var("SEMBLE_TELEMETRY_PATH", v),
            None => std::env::remove_var("SEMBLE_TELEMETRY_PATH"),
        }
        match prev_en {
            Some(v) => std::env::set_var("SEMBLE_TELEMETRY", v),
            None => std::env::remove_var("SEMBLE_TELEMETRY"),
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn feedback_rejects_out_of_range_rating() {
        assert!(record_feedback("test", 6, None).is_err());
        assert!(record_feedback("test", -1, None).is_err());
    }

    #[test]
    fn feedback_writes_local_jsonl_record() {
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        let path = std::env::temp_dir().join(format!(
            "semble-telemetry-{}-{}.jsonl",
            std::process::id(),
            NEXT_ID.load(Ordering::Relaxed)
        ));
        let previous = std::env::var_os("SEMBLE_TELEMETRY_PATH");
        let previous_enabled = std::env::var_os("SEMBLE_TELEMETRY");
        std::env::set_var("SEMBLE_TELEMETRY_PATH", &path);
        std::env::remove_var("SEMBLE_TELEMETRY");

        record_feedback("record-1", 5, Some("relevant")).expect("write feedback");
        let line = fs::read_to_string(&path).expect("read feedback");
        let value: serde_json::Value = serde_json::from_str(line.trim()).expect("valid JSON");
        assert_eq!(value["kind"], "feedback");
        assert_eq!(value["record_id"], "record-1");
        assert_eq!(value["rating"], 5);

        match previous {
            Some(value) => std::env::set_var("SEMBLE_TELEMETRY_PATH", value),
            None => std::env::remove_var("SEMBLE_TELEMETRY_PATH"),
        }
        match previous_enabled {
            Some(value) => std::env::set_var("SEMBLE_TELEMETRY", value),
            None => std::env::remove_var("SEMBLE_TELEMETRY"),
        }
        let _ = fs::remove_file(path);
    }
}
