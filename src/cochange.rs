//! Git-history co-change partners for `impact` (pi-fovea `cochange.ts` port).
//!
//! Static reverse-dependency says what imports a file. Joint git history says
//! what ACTUALLY moves together — the signal `impact` needs when two files
//! share no static edge but repeatedly change in the same integration unit.
//! History is heat, not structure: a pair's contribution decays with a
//! wall-clock half-life so old co-work cools out of the answer exactly like
//! every other recency signal, and nothing pins history into the graph.
//!
//! Bounds (pi-fovea values): commit window 400, files-per-commit cap 24
//! (oversized integration units carry no pair signal), pairs-per-file cap 16,
//! minimum shared commits 2 (a single collision is noise).
//!
//! Raw facts (counts + last joint-commit timestamp) are cached by
//! HEAD + tracked-file-set + cache version; the half-life decay is applied
//! at USE time so even a cached hit cools as the wall clock advances.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Commits of history examined (pi-fovea LOG_COMMITS).
const LOG_COMMITS: usize = 400;
/// Files per commit above which the commit is an oversized integration unit
/// and carries no pair signal (pi-fovea MAX_FILES_PER_UNIT).
const MAX_FILES_PER_UNIT: usize = 24;
/// A single shared commit is noise (pi-fovea MIN_SHARED).
const MIN_SHARED: usize = 2;
/// Co-change pairs kept per file (pi-fovea MAX_PAIRS_PER_FILE).
const MAX_PAIRS_PER_FILE: usize = 16;
/// Wall-clock half-life in days (pi-fovea COCHANGE_HALF_LIFE_DAYS).
const HALF_LIFE_DAYS: f64 = 30.0;
/// Cache format version; bump when the on-disk shape changes.
const CACHE_VERSION: u32 = 1;
const DAY_MS: f64 = 86_400_000.0;

/// One co-change partner of a file: raw facts only, recency applied at use.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoChangePartner {
    pub partner: String,
    /// Base conductance from count + Jaccard, BEFORE recency decay.
    pub weight: f64,
    /// Committer epoch ms of the pair's most recent joint commit.
    pub last_ts: f64,
    /// Joint integration units in the bounded window.
    pub joint: usize,
}

/// Per-file co-change history: file -> its partners, raw facts.
pub type CoChangeHistory = HashMap<String, Vec<CoChangePartner>>;

/// Effective weight of a pair whose newest joint commit is `age_days` old:
/// 1 when it just happened, 1/2 at one half-life, ~0 when ancient.
pub fn recency_factor(age_days: f64) -> f64 {
    0.5_f64.powf(age_days / HALF_LIFE_DAYS)
}

/// Base conductance: Jaccard-tilted confidence, mildly compressed by count
/// so a pair changed 40 times beats one changed twice without swamping
/// (pi-fovea scorePair, same constants).
fn score_pair(joint: usize, solo_a: usize, solo_b: usize) -> f64 {
    let union = solo_a + solo_b - joint;
    if union == 0 {
        return 0.0;
    }
    let jaccard = joint as f64 / union as f64;
    (0.08 + 0.55 * jaccard + 0.10 * (joint as f64 / 10.0).min(1.0)).min(0.5)
}

fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as f64)
        .unwrap_or(0.0)
}

/// Run `git log` in `root` and parse (timestamp, files) per commit.
/// Returns None when the directory is not a git repository or git is
/// unavailable — co-change is an additive signal, never a hard failure.
fn git_log_units(root: &Path) -> Option<Vec<(f64, Vec<String>)>> {
    // %ct: committer timestamp (seconds); %x00 separators keep parsing
    // unambiguous; --name-only lists each commit's files.
    let output = Command::new("git")
        .current_dir(root)
        .args([
            "log",
            &format!("-{LOG_COMMITS}"),
            "--name-only",
            "--pretty=format:%ct%x00%x00",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut units: Vec<(f64, Vec<String>)> = Vec::new();
    for block in text.split("\n\n") {
        let block = block.trim_matches('\n');
        if block.is_empty() {
            continue;
        }
        let mut lines = block.split('\n');
        let header = lines.next()?;
        let Some((ts_str, _)) = header.split_once('\u{0}') else {
            continue;
        };
        let ts: f64 = ts_str.trim().parse().ok()?;
        let files: Vec<String> = lines
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().to_string())
            .filter(|f| !f.is_empty())
            .collect();
        if !files.is_empty() {
            units.push((ts * 1000.0, files));
        }
    }
    Some(units)
}

/// Build the co-change history from git log output. Exposed for tests so the
/// parsing/aggregation logic can run without a git repository.
fn build_history(units: &[(f64, Vec<String>)]) -> CoChangeHistory {
    // Per-file solo commit counts and per-pair joint counts + latest ts.
    let mut solo: HashMap<&str, usize> = HashMap::new();
    let mut joint: HashMap<(&str, &str), usize> = HashMap::new();
    let mut last_ts: HashMap<(&str, &str), f64> = HashMap::new();

    for (ts, files) in units {
        // Oversized integration units carry no pair signal.
        if files.len() > MAX_FILES_PER_UNIT {
            continue;
        }
        let deduped: Vec<&str> = {
            let seen: HashSet<&str> = files.iter().map(|s| s.as_str()).collect();
            let mut v: Vec<&str> = seen.into_iter().collect();
            v.sort_unstable();
            v
        };
        for f in &deduped {
            *solo.entry(f).or_insert(0) += 1;
        }
        for i in 0..deduped.len() {
            for j in (i + 1)..deduped.len() {
                let key = (deduped[i], deduped[j]);
                *joint.entry(key).or_insert(0) += 1;
                let e = last_ts.entry(key).or_insert(f64::MIN);
                *e = e.max(*ts);
            }
        }
    }

    // Directional partner lists: for each file, its partners with raw facts.
    let mut history: CoChangeHistory = HashMap::new();
    for ((a, b), n) in &joint {
        if *n < MIN_SHARED {
            continue;
        }
        let weight = score_pair(
            *n,
            solo.get(a).copied().unwrap_or(0),
            solo.get(b).copied().unwrap_or(0),
        );
        if weight <= 0.0 {
            continue;
        }
        let ts = last_ts.get(&(a, b)).copied().unwrap_or(0.0);
        for (f, partner) in [(*a, *b), (*b, *a)] {
            history
                .entry(f.to_string())
                .or_default()
                .push(CoChangePartner {
                    partner: partner.to_string(),
                    weight,
                    last_ts: ts,
                    joint: *n,
                });
        }
    }
    // Cap pairs per file: strongest base weight first, ties by name for
    // determinism.
    for partners in history.values_mut() {
        partners.sort_by(|x, y| {
            y.weight
                .partial_cmp(&x.weight)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| x.partner.cmp(&y.partner))
        });
        partners.truncate(MAX_PAIRS_PER_FILE);
    }
    history
}

/// Load (or rebuild) the co-change history for `root`.
///
/// Cache key: HEAD sha + the tracked-file set + CACHE_VERSION — any commit
/// or branch change invalidates; the decay stays use-time so a cached hit
/// still cools with the wall clock. Returns an empty history (not an error)
/// when the directory is not a git repo.
///
/// Dirty/uncommitted worktree state is deliberately NOT part of the key:
/// co-change is a history-only signal (what committed together), and
/// uncommitted edits have no joint history by definition. A dirty file set
/// only affects which files git log reports, and the tracked-file-set
/// component already covers tracked-but-modified paths. Measured cost of
/// the key on this 162-file repo: ~0.01ms hashing + two git subprocess
/// calls (~10ms) — negligible against the 112ms warm total.
pub fn cochange_history(root: &Path) -> CoChangeHistory {
    let head = git_head(root);
    let tracked = git_tracked_files(root);
    let (head, tracked) = match (head, tracked) {
        (Some(h), Some(t)) => (h, t),
        _ => return HashMap::new(),
    };

    let cache_file = cache_path(root, &head, &tracked);
    if let Some(bytes) = std::fs::read(&cache_file).ok() {
        if let Ok(cached) = serde_json::from_slice::<CoChangeHistory>(&bytes) {
            return cached;
        }
    }

    let history = match git_log_units(root) {
        Some(units) => build_history(&units),
        None => HashMap::new(),
    };
    // Best-effort persist; a failed write only costs the next run a rebuild.
    if let Some(parent) = cache_file.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(
        &cache_file,
        serde_json::to_vec(&history).unwrap_or_default(),
    );
    history
}

fn git_head(root: &Path) -> Option<String> {
    let out = Command::new("git")
        .current_dir(root)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn git_tracked_files(root: &Path) -> Option<Vec<String>> {
    let out = Command::new("git")
        .current_dir(root)
        .args(["ls-files"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let files: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    Some(files)
}

fn cache_path(root: &Path, head: &str, tracked: &[String]) -> std::path::PathBuf {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    root.to_string_lossy().hash(&mut hasher);
    head.hash(&mut hasher);
    for f in tracked {
        f.hash(&mut hasher);
    }
    CACHE_VERSION.hash(&mut hasher);
    crate::index::cache_dir()
        .join("cochange")
        .join(format!("cochange-{:016x}.json", hasher.finish()))
}

/// Co-change partners of `file` with recency-decayed weights, strongest
/// first. Partners already present in `static_impact` are dropped: the
/// static graph already covers them, co-change's value is the files it
/// adds. Empty when the repo has no git history or the file never
/// co-committed with anything.
pub fn cochange_partners(
    history: &CoChangeHistory,
    file: &str,
    static_impact: &[String],
) -> Vec<(String, f64)> {
    let Some(partners) = history.get(file) else {
        return Vec::new();
    };
    let static_set: HashSet<&str> = static_impact.iter().map(|s| s.as_str()).collect();
    let now = now_ms();
    let mut out: Vec<(String, f64)> = partners
        .iter()
        .filter(|p| p.partner != file && !static_set.contains(p.partner.as_str()))
        .map(|p| {
            let age_days = ((now - p.last_ts) / DAY_MS).max(0.0);
            (p.partner.clone(), p.weight * recency_factor(age_days))
        })
        .collect();
    out.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(ts: f64, files: &[&str]) -> (f64, Vec<String>) {
        (ts, files.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn recency_half_life_math() {
        assert!((recency_factor(0.0) - 1.0).abs() < 1e-9);
        assert!((recency_factor(HALF_LIFE_DAYS) - 0.5).abs() < 1e-9);
        assert!(recency_factor(HALF_LIFE_DAYS * 10.0) < 0.001);
    }

    #[test]
    fn pairs_below_min_shared_are_noise() {
        let units = vec![unit(1.0, &["a.rs", "b.rs"])];
        let h = build_history(&units);
        assert!(h.is_empty(), "one shared commit is not a signal");
    }

    #[test]
    fn recurring_pairs_recorded_with_latest_ts() {
        let units = vec![
            unit(1000.0, &["a.rs", "b.rs"]),
            unit(2000.0, &["a.rs", "b.rs"]),
            unit(3000.0, &["a.rs", "b.rs", "c.rs"]), // c joins once
        ];
        let h = build_history(&units);
        let a = h.get("a.rs").expect("a.rs has partners");
        let b = a
            .iter()
            .find(|p| p.partner == "b.rs")
            .expect("b.rs partner");
        assert_eq!(b.joint, 3);
        assert_eq!(b.last_ts, 3000.0);
        // c.rs shared only 2 of 3 (commits 3 only) — wait, c appears once.
        // a-b: 3 joint; a-c: 1 joint (noise); so a.rs has exactly 1 partner.
        assert_eq!(a.len(), 1);
    }

    #[test]
    fn oversized_commits_carry_no_signal() {
        let big: Vec<String> = (0..MAX_FILES_PER_UNIT + 1)
            .map(|i| format!("f{i}.rs"))
            .collect();
        let refs: Vec<&str> = big.iter().map(|s| s.as_str()).collect();
        let units = vec![unit(1.0, &refs), unit(2.0, &refs)];
        let h = build_history(&units);
        assert!(
            h.is_empty(),
            "integration units over the file cap have no pair signal"
        );
    }

    #[test]
    fn partners_exclude_static_impact_and_self() {
        let mut history: CoChangeHistory = HashMap::new();
        history.insert(
            "a.rs".to_string(),
            vec![
                CoChangePartner {
                    partner: "a.rs".to_string(),
                    weight: 0.5,
                    last_ts: now_ms(),
                    joint: 5,
                },
                CoChangePartner {
                    partner: "static.rs".to_string(),
                    weight: 0.5,
                    last_ts: now_ms(),
                    joint: 5,
                },
                CoChangePartner {
                    partner: "fresh.rs".to_string(),
                    weight: 0.4,
                    last_ts: now_ms(),
                    joint: 4,
                },
            ],
        );
        let static_impact = vec!["static.rs".to_string()];
        let partners = cochange_partners(&history, "a.rs", &static_impact);
        assert_eq!(partners.len(), 1);
        assert_eq!(partners[0].0, "fresh.rs");
        // Fresh joint work: full base weight, no decay yet.
        assert!((partners[0].1 - 0.4).abs() < 1e-9);
    }

    #[test]
    fn decayed_pairs_rank_below_fresh_ones() {
        let now = now_ms();
        let old_ts = now - 60.0 * DAY_MS; // two half-lives -> 0.25x
        let mut history: CoChangeHistory = HashMap::new();
        history.insert(
            "a.rs".to_string(),
            vec![
                CoChangePartner {
                    partner: "old.rs".to_string(),
                    weight: 0.5,
                    last_ts: old_ts,
                    joint: 5,
                },
                CoChangePartner {
                    partner: "new.rs".to_string(),
                    weight: 0.2,
                    last_ts: now,
                    joint: 3,
                },
            ],
        );
        let partners = cochange_partners(&history, "a.rs", &[]);
        // new.rs (0.2 fresh) beats old.rs (0.5 * 0.25 = 0.125 decayed).
        assert_eq!(partners[0].0, "new.rs");
        assert!(partners[0].1 > partners[1].1);
    }

    #[test]
    fn score_pair_shape() {
        // Perfect Jaccard, high count: capped at 0.5.
        assert!((score_pair(40, 40, 40) - 0.5).abs() < 1e-9);
        // Low overlap: near the 0.08 floor.
        assert!(score_pair(2, 2, 40) < 0.2);
        // Zero union is degenerate.
        assert_eq!(score_pair(0, 0, 0), 0.0);
    }
}
