//! Query-time workspace scope: ordered path globs plus a language filter.
//!
//! Index scope (`--content`) decides what gets *built*; this decides what one
//! *query* may look at, so narrowing a search never costs a rebuild. Rules are
//! evaluated in the order given and the last match wins, with `!` marking an
//! exclusion - the same mental model as `rg --glob`, so an agent can transfer
//! what it already knows.

use std::path::Path;

use globset::{GlobBuilder, GlobSet, GlobSetBuilder};

/// One compiled rule: the pattern variants to try, and whether it excludes.
#[derive(Clone, Debug)]
struct Rule {
    set: GlobSet,
    exclude: bool,
}

/// What a single query is allowed to see. Empty means "no restriction".
#[derive(Clone, Debug, Default)]
pub struct QueryScope {
    rules: Vec<Rule>,
    langs: Vec<String>,
}

/// A pattern with no separator is a basename rule (`*.ts` must reach
/// `src/a/b/x.ts`); with a separator it is path-anchored like `rg -g`.
/// `**/{pattern}` then also has to cover the zero-directory case, which
/// globset's `**` does not guarantee, so both forms are kept.
fn rule_for(pattern: &str) -> Option<GlobSet> {
    let mut builder = GlobSetBuilder::new();
    let mut added = false;
    let mut add = |glob: String| {
        if let Ok(g) = GlobBuilder::new(&glob).literal_separator(true).build() {
            builder.add(g);
            added = true;
        }
    };
    let anchored = pattern.contains('/');
    add(pattern.to_string());
    if !anchored {
        add(format!("**/{pattern}"));
    }
    if added { Some(builder.build().ok()?) } else { None }
}

impl QueryScope {
    /// Builds a scope from CLI/MCP input. Returns the first unusable pattern
    /// so a typo fails loudly instead of quietly matching nothing.
    pub fn new(globs: &[String], langs: &[String]) -> Result<Self, String> {
        let mut rules = Vec::new();
        for raw in globs {
            let (exclude, pattern) = match raw.strip_prefix('!') {
                Some(rest) => (true, rest.trim_start()),
                None => (false, raw.as_str()),
            };
            if pattern.is_empty() {
                return Err(format!("empty glob in {raw:?}"));
            }
            let set = rule_for(pattern).ok_or_else(|| format!("invalid glob: {raw}"))?;
            rules.push(Rule { set, exclude });
        }
        Ok(Self {
            rules,
            langs: langs
                .iter()
                .map(|l| l.trim().to_ascii_lowercase())
                .filter(|l| !l.is_empty())
                .collect(),
        })
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty() && self.langs.is_empty()
    }

    /// Path-only verdict, for callers that filter before language is known.
    ///
    /// Rules follow `rg --glob`: ordered, last match wins, and once any
    /// positive rule exists the default flips to "excluded" - otherwise
    /// `-g '*.ts'` would quietly keep every other file in scope.
    pub fn matches_path(&self, rel_path: &str) -> bool {
        let normalized = Path::new(rel_path)
            .to_string_lossy()
            .replace('\\', "/");
        let mut included = !self.rules.iter().any(|rule| !rule.exclude);
        for rule in &self.rules {
            if rule.set.is_match(normalized.as_str()) {
                included = !rule.exclude;
            }
        }
        included
    }

    pub fn matches_language(&self, language: Option<&str>) -> bool {
        if self.langs.is_empty() {
            return true;
        }
        language
            .map(|l| self.langs.iter().any(|wanted| wanted == l))
            .unwrap_or(false)
    }

    pub fn matches_chunk(&self, chunk: &crate::types::Chunk) -> bool {
        self.matches_path(&chunk.file_path) && self.matches_language(chunk.language.as_deref())
    }

    /// Human-readable echo of the restriction, for output footers.
    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if !self.rules.is_empty() {
            parts.push(format!("{} glob(s)", self.rules.len()));
        }
        if !self.langs.is_empty() {
            parts.push(format!("lang={}", self.langs.join(",")));
        }
        parts.join(" ")
    }
}

#[cfg(test)]
mod tests {
    use super::QueryScope;

    #[test]
    fn exclude_bare_basename() {
        let scope = QueryScope::new(&["!auth.py".to_string()], &[]).unwrap();
        assert!(!scope.matches_path("auth.py"));
        assert!(scope.matches_path("sessions.py"));
        assert!(!scope.matches_path("src/auth.py"));
    }
    use crate::types::Chunk;

    fn scope(globs: &[&str]) -> QueryScope {
        let owned: Vec<String> = globs.iter().map(|s| s.to_string()).collect();
        QueryScope::new(&owned, &[]).unwrap()
    }

    fn chunk(path: &str, lang: Option<&str>) -> Chunk {
        Chunk::new("body".into(), path.into(), 1, 2, lang.map(|l| l.to_string()))
    }

    #[test]
    fn basename_glob_reaches_nested_files() {
        let s = scope(&["*.ts"]);
        assert!(s.matches_path("a.ts"));
        assert!(s.matches_path("src/deep/x.ts"));
        assert!(!s.matches_path("src/deep/x.tsx"));
    }

    #[test]
    fn directory_glob_is_path_anchored() {
        let s = scope(&["src/**"]);
        assert!(s.matches_path("src/a/b.rs"));
        assert!(!s.matches_path("lib/a.rs"));
        // A nested directory rule still matches its full path form.
        let s = scope(&["*/generated/**"]);
        assert!(s.matches_path("api/generated/models.ts"));
    }

    #[test]
    fn last_matching_rule_wins() {
        let s = scope(&["src/**", "!src/generated/**"]);
        assert!(s.matches_path("src/main.rs"));
        assert!(!s.matches_path("src/generated/table.rs"));
        // Re-including after an exclusion is legal and ordered.
        let s = scope(&["**/*.rs", "!src/**", "src/keep.rs"]);
        assert!(s.matches_path("src/keep.rs"));
        assert!(!s.matches_path("src/drop.rs"));
        assert!(s.matches_path("crates/x/lib.rs"));
    }

    #[test]
    fn language_filter_needs_a_known_language() {
        let owned = |langs: &[&str]| -> Vec<String> { langs.iter().map(|s| s.to_string()).collect() };
        let s = QueryScope::new(&[], &owned(&["rust"])).unwrap();
        assert!(s.matches_chunk(&chunk("a.rs", Some("rust"))));
        assert!(!s.matches_chunk(&chunk("a.py", Some("python"))));
        // No language recorded (plain text) is not a match when filtering.
        assert!(!s.matches_chunk(&chunk("NOTES", None)));
        assert!(s.matches_path("anything/at/all"));
    }

    #[test]
    fn empty_scope_restricts_nothing() {
        let s = QueryScope::default();
        assert!(s.is_empty());
        assert!(s.matches_path("x/y.rs"));
        assert!(s.matches_language(None));
    }

    #[test]
    fn bad_pattern_is_reported_not_swallowed() {
        let owned: Vec<String> = vec!["!".to_string()];
        assert!(QueryScope::new(&owned, &[]).is_err());
        let broken: Vec<String> = vec!["src/[.ts".to_string()];
        assert!(QueryScope::new(&broken, &[]).is_err());
    }

    #[test]
    fn negative_only_rules_keep_everything_else() {
        // `!` alone subtracts from the full tree; it is not a whitelist.
        let s = scope(&["!src/generated/**"]);
        assert!(s.matches_path("src/main.rs"));
        assert!(s.matches_path("docs/readme.md"));
        assert!(!s.matches_path("src/generated/table.rs"));
    }
}
