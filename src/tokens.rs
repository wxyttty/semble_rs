use once_cell::sync::Lazy;
use regex::Regex;

static TOKEN_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"[\p{L}_][\p{L}\p{N}_]*").unwrap());
static CJK_RUN_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"[\u{3400}-\u{9FFF}\u{F900}-\u{FAFF}\u{3040}-\u{30FF}\u{AC00}-\u{D7AF}]+").unwrap());
const CJK_QUERY_ALIAS_DATA: &str = include_str!("../assets/query_aliases.tsv");

// Focused-view extraction only activates on issue-length queries that carry
// strong lexical signals, so ordinary short queries keep their exact current
// behaviour.
const FOCUSED_MIN_WORDS: usize = 12;
const FOCUSED_MAX_CHARS: usize = 400;
const FOCUSED_TITLE_MAX_CHARS: usize = 120;

static FOCUS_CODE_SPAN_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"`([^`\n]{2,80})`").unwrap());
static FOCUS_PATH_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b\w[\w\-]*(?:/[\w\-\.]+)+\.[A-Za-z]{1,5}\b").unwrap());
static FOCUS_DOTTED_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b").unwrap());
static FOCUS_SNAKE_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b").unwrap());
static FOCUS_CAMEL_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b[a-z]+(?:[A-Z][a-z0-9]+)+\b").unwrap());
// URLs and domain names look like paths or dotted identifiers but point at
// documentation websites, not source files; they must not enter the view.
static FOCUS_URL_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)\b[a-z][a-z0-9+.\-]*://\S+").unwrap());
static FOCUS_DOMAIN_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)\b[\w\-]+(?:\.[\w\-]+)*\.(?:com|org|net|io|dev|gov|edu|info)\b").unwrap()
});

fn push_focused_part(
    parts: &mut Vec<String>,
    seen: &mut std::collections::HashSet<String>,
    part: String,
) {
    let trimmed = part.trim().to_string();
    if trimmed.is_empty() {
        return;
    }
    let key = trimmed.to_lowercase();
    if seen.insert(key) {
        parts.push(trimmed);
    }
}

/// Extract a focused sub-query (title, code spans, paths, identifiers) from
/// issue-style inputs. Returns `None` for short queries or issues without
/// strong lexical signals; callers must treat `None` as "no behaviour change".
pub fn extract_focused_query(query: &str) -> Option<String> {
    if query.split_whitespace().count() < FOCUSED_MIN_WORDS {
        return None;
    }
    let mut parts: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let cleaned = FOCUS_URL_RE.replace_all(query, " ");
    let cleaned = FOCUS_DOMAIN_RE.replace_all(&cleaned, " ");
    let mut lines = cleaned
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty());
    let first_line = lines.next().unwrap_or("");
    if query.lines().count() > 1 && first_line.len() <= FOCUSED_TITLE_MAX_CHARS {
        push_focused_part(&mut parts, &mut seen, first_line.to_string());
    }
    for regex in [
        &FOCUS_CODE_SPAN_RE,
        &FOCUS_PATH_RE,
        &FOCUS_DOTTED_RE,
        &FOCUS_SNAKE_RE,
        &FOCUS_CAMEL_RE,
    ] {
        for mat in regex.find_iter(&cleaned) {
            push_focused_part(&mut parts, &mut seen, mat.as_str().to_string());
        }
    }
    // A title alone is not enough; require at least one strong signal beyond it.
    if parts.len() < 2 {
        return None;
    }
    let mut focused = String::new();
    for part in parts {
        if focused.len() + part.len() > FOCUSED_MAX_CHARS {
            break;
        }
        if !focused.is_empty() {
            focused.push(' ');
        }
        focused.push_str(&part);
    }
    Some(focused)
}

// Anchors shorter than this are mostly prose fragments; longer than the
// focused cap they would be whole sentences rather than identifiers.
const ANCHOR_MIN_CHARS: usize = 4;
const ANCHOR_MAX_TERMS: usize = 40;

/// Extract individual identifier anchors (code spans, paths, dotted names,
/// snake_case, camelCase) from issue-style queries for line-level span
/// selection. Unlike `extract_focused_query` this returns raw terms instead
/// of a joined sub-query and never gates on word count: callers treat empty
/// output as "no lexical evidence", not "no behaviour change".
pub fn extract_anchor_terms(query: &str) -> Vec<String> {
    let cleaned = FOCUS_URL_RE.replace_all(query, " ");
    let cleaned = FOCUS_DOMAIN_RE.replace_all(&cleaned, " ");
    let mut candidates: Vec<&str> = Vec::new();
    for regex in [
        &FOCUS_SNAKE_RE,
        &FOCUS_CAMEL_RE,
        &FOCUS_DOTTED_RE,
        &FOCUS_PATH_RE,
        &FOCUS_CODE_SPAN_RE,
    ] {
        for mat in regex.find_iter(&cleaned) {
            candidates.push(mat.as_str());
        }
    }
    // Structured identifier patterns come first so prose-heavy code spans
    // cannot crowd real identifiers out of the term cap.
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut terms: Vec<String> = Vec::new();
    for candidate in candidates {
        let term = candidate.trim();
        if term.len() < ANCHOR_MIN_CHARS || term.len() > FOCUSED_MAX_CHARS {
            continue;
        }
        if seen.insert(term.to_lowercase()) {
            terms.push(term.to_string());
        }
        if terms.len() >= ANCHOR_MAX_TERMS {
            break;
        }
    }
    terms
}

pub fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}'
    )
}

pub fn contains_cjk(text: &str) -> bool {
    text.chars().any(is_cjk_char)
}

/// Query-gate helper: CJK ideographs AND Hangul. Non-Latin queries lean on
/// the lexical channel (the static code model's semantic space is
/// English-trained); indexing keeps using `is_cjk_char` so
/// Korean content tokenization is unchanged.
pub fn contains_cjk_or_hangul(text: &str) -> bool {
    text.chars().any(|ch| {
        is_cjk_char(ch)
            || matches!(ch, '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}' | '\u{AC00}'..='\u{D7A3}')
    })
}

pub fn is_architecture_query(query: &str) -> bool {
    let lower = query.trim().to_ascii_lowercase();
    let has_english_question = lower
        .split_whitespace()
        .any(|word| matches!(word, "how" | "where" | "what" | "why"));
    if has_english_question {
        return true;
    }
    let latin_terms = lower
        .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
        .filter(|word| word.chars().any(|ch| ch.is_ascii_alphabetic()))
        .count();
    latin_terms < 3
        && [
            "\u{5982}\u{4f55}",
            "\u{600e}\u{4e48}",
            "\u{600e}\u{6837}",
            "\u{54ea}\u{91cc}",
            "\u{5728}\u{54ea}",
            "\u{54ea}\u{4e9b}",
            "\u{4e3a}\u{4ec0}\u{4e48}",
        ]
        .iter()
        .any(|marker| query.contains(marker))
}

/// CJK runs carry no word boundaries, so a whole-run token almost never
/// equals a query's whole-run token. Overlapping character bigrams make any
/// shared substring meet (upstream semble `_cjk_bigrams`); unigrams are
/// deliberately skipped because single characters match nearly every
/// document and drown the signal. A lone character is still emitted so
/// short names stay findable.
fn push_cjk_terms(output: &mut Vec<String>, token: &str) {
    let chars: Vec<char> = token.chars().collect();
    match chars.len() {
        0 => {}
        1 => output.push(token.to_string()),
        _ => {
            for i in 0..chars.len() - 1 {
                let bigram: String = chars[i..i + 2].iter().collect();
                output.push(bigram);
            }
        }
    }
}

/// Overlapping character bigrams for each CJK run in `text` (query-side
/// mirror of the document-side indexing done by `push_cjk_terms`).
pub fn cjk_bigrams_of(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for run in CJK_RUN_RE.find_iter(text) {
        let chars: Vec<char> = run.as_str().chars().collect();
        if chars.len() == 1 {
            out.push(run.as_str().to_string());
        } else {
            for i in 0..chars.len() - 1 {
                let bg: String = chars[i..i + 2].iter().collect();
                out.push(bg);
            }
        }
    }
    out
}

fn push_script_runs(output: &mut Vec<String>, token: &str) {
    let mut run = String::new();
    let mut run_is_cjk: Option<bool> = None;
    for ch in token.chars() {
        let is_cjk = is_cjk_char(ch);
        if run_is_cjk.is_some_and(|previous| previous != is_cjk) {
            if run_is_cjk == Some(true) {
                push_cjk_terms(output, &run);
            } else {
                output.extend(split_identifier(&run));
            }
            run.clear();
        }
        run.push(ch);
        run_is_cjk = Some(is_cjk);
    }
    if run_is_cjk == Some(true) {
        push_cjk_terms(output, &run);
    } else {
        output.extend(split_identifier(&run));
    }
}

fn split_camel_case(token: &str) -> Vec<String> {
    let chars: Vec<char> = token.chars().collect();
    if chars.is_empty() {
        return Vec::new();
    }
    let mut parts = Vec::new();
    let mut start = 0;

    for i in 1..chars.len() {
        let should_split = (chars[i - 1].is_lowercase() && chars[i].is_uppercase())
            || (i + 1 < chars.len()
                && chars[i - 1].is_uppercase()
                && chars[i].is_uppercase()
                && chars[i + 1].is_lowercase())
            || (chars[i - 1].is_alphabetic() && chars[i].is_ascii_digit())
            || (chars[i - 1].is_ascii_digit() && chars[i].is_alphabetic());

        if should_split {
            let part: String = chars[start..i].iter().collect();
            if !part.is_empty() {
                parts.push(part.to_lowercase());
            }
            start = i;
        }
    }

    if start < chars.len() {
        let part: String = chars[start..].iter().collect();
        if !part.is_empty() {
            parts.push(part.to_lowercase());
        }
    }

    parts
}

pub fn split_identifier(token: &str) -> Vec<String> {
    let lower = token.to_lowercase();
    let parts: Vec<String> = if token.contains('_') {
        lower
            .split('_')
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect()
    } else {
        split_camel_case(token)
    };

    if parts.len() >= 2 {
        let mut result = vec![lower];
        result.extend(parts);
        result
    } else {
        vec![lower]
    }
}

pub fn tokenize(text: &str) -> Vec<String> {
    let mut result = Vec::new();
    for mat in TOKEN_RE.find_iter(text) {
        push_script_runs(&mut result, mat.as_str());
    }
    result
}

/// Tokenize a user query and add high-precision concept-to-code aliases.
/// Index documents continue to use `tokenize`; aliases are query-only so
/// English code identifiers remain unchanged while concept queries (Chinese
/// or English) can reach BM25 and path-aware reranking.
///
/// English phrases ("error handling", "retry logic", ...) match
/// case-insensitively on the lowercased query, mirroring OCE's
/// `enrich_lexical_query`: concept queries share no surface tokens with the
/// code that implements them, so the lexical channel needs the bridge. The
/// `latin_terms >= 3` early return stays: a query that already carries three
/// Latin terms has its own lexical anchors and needs no projection (OCE's
/// measured blind spot is concept-only queries, not identifier-rich ones).
pub fn tokenize_query(text: &str) -> Vec<String> {
    let mut result = tokenize(text);
    let latin_terms = result
        .iter()
        .filter(|term| term.chars().any(|ch| ch.is_ascii_alphabetic()))
        .count();
    let lower = text.to_lowercase();
    // Pass 1: which alias rows match? CJK phrases match on the raw text
    // (substring semantics); ASCII phrases match on the lowercased text so
    // "Error Handling" hits the same row as "error handling".
    let mut matched_rows: Vec<(&str, &str)> = Vec::new();
    for line in CJK_QUERY_ALIAS_DATA.lines() {
        let Some((phrase, aliases)) = line.split_once('\t') else {
            continue;
        };
        let matched = if phrase.is_ascii() {
            lower.contains(phrase)
        } else {
            text.contains(phrase)
        };
        if matched {
            matched_rows.push((phrase, aliases));
        }
    }
    // The latin_terms>=3 guard exists for CJK queries: an identifier-rich
    // query has its own lexical anchors and appended aliases only dilute
    // exact evidence. It must NOT block an English concept phrase —
    // "how is error handling done" carries five Latin terms yet is exactly
    // the concept query the alias row exists for. So: the guard applies
    // only when no ASCII phrase matched (CJK rows keep the original guard
    // semantics; ASCII rows override it).
    let ascii_matched = matched_rows.iter().any(|(phrase, _)| phrase.is_ascii());
    if latin_terms >= 3 && !ascii_matched {
        return result;
    }
    for (_, aliases) in matched_rows {
        for alias in aliases.split(',') {
            for token in split_identifier(alias) {
                if !result.contains(&token) {
                    result.push(token);
                }
            }
        }
    }
    result
}

/// Build a conservative English projection for semantic encoders.
///
/// Only phrases in the query alias table trigger projection. Queries without
/// a high-confidence match stay untouched; matched queries retain ASCII code
/// terms and aliases while dropping untranslated CJK prose.
pub fn semantic_query(text: &str) -> String {
    // ASCII phrases are detected case-insensitively and replaced on the
    // LOWERCASED text — replacing on the original would find nothing for
    // "Error Handling" after "error handling" matched. CJK rows keep raw
    // substring semantics on the original (case is not a CJK concept).
    let mut ascii_matched = false;
    let mut lowered = text.to_lowercase();
    for line in CJK_QUERY_ALIAS_DATA.lines() {
        let Some((phrase, aliases)) = line.split_once('\t') else {
            continue;
        };
        if phrase.is_ascii() && lowered.contains(phrase) {
            ascii_matched = true;
            lowered = lowered.replace(phrase, &format!(" {} ", aliases.replace(',', " ")));
        }
    }
    let mut projected = if ascii_matched { lowered } else { text.to_string() };
    let mut matched_alias = ascii_matched;
    for line in CJK_QUERY_ALIAS_DATA.lines() {
        let Some((phrase, aliases)) = line.split_once('\t') else {
            continue;
        };
        if !phrase.is_ascii() && projected.contains(phrase) {
            matched_alias = true;
            projected = projected.replace(phrase, &format!(" {} ", aliases.replace(',', " ")));
        }
    }
    if !matched_alias {
        return text.to_string();
    }

    let mut normalized = String::with_capacity(projected.len());
    for ch in projected.chars() {
        if is_cjk_char(ch) || !(ch.is_ascii_alphanumeric() || "_+.#/-".contains(ch)) {
            normalized.push(' ');
        } else {
            normalized.push(ch);
        }
    }
    let normalized = normalized.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        text.to_string()
    } else {
        normalized
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_identifier_snake_case() {
        assert_eq!(split_identifier("my_func"), vec!["my_func", "my", "func"]);
    }

    #[test]
    fn test_split_identifier_camel_case() {
        assert_eq!(
            split_identifier("HandlerStack"),
            vec!["handlerstack", "handler", "stack"]
        );
    }

    #[test]
    fn test_split_identifier_simple() {
        assert_eq!(split_identifier("simple"), vec!["simple"]);
    }

    #[test]
    fn test_tokenize() {
        let tokens = tokenize("my_func getFoo");
        assert!(tokens.contains(&"my_func".to_string()));
        assert!(tokens.contains(&"my".to_string()));
        assert!(tokens.contains(&"func".to_string()));
        assert!(tokens.contains(&"getfoo".to_string()));
        assert!(tokens.contains(&"get".to_string()));
        assert!(tokens.contains(&"foo".to_string()));
    }

    #[test]
    fn test_tokenize_korean() {
        let tokens = tokenize("의존성 그래프 구축");
        assert!(tokens.contains(&"의존성".to_string()));
        assert!(tokens.contains(&"그래프".to_string()));
        assert!(tokens.contains(&"구축".to_string()));
    }

    #[test]
    fn test_tokenize_mixed_korean_english() {
        let tokens = tokenize("Tree-sitter AST 기반 청킹");
        assert!(tokens.contains(&"tree".to_string()));
        assert!(tokens.contains(&"sitter".to_string()));
        assert!(tokens.contains(&"기반".to_string()));
        assert!(tokens.contains(&"청킹".to_string()));
    }

    #[test]
    fn test_tokenize_chinese_splits_mixed_scripts() {
        // CJK runs index as overlapping bigrams: "如何校验" -> 如何/何校/校验.
        let tokens = tokenize("cache\u{5982}\u{4f55}\u{6821}\u{9a8c}changed");
        assert!(tokens.contains(&"cache".to_string()));
        assert!(tokens.contains(&"\u{5982}\u{4f55}".to_string()));
        assert!(tokens.contains(&"\u{6821}\u{9a8c}".to_string()));
        assert!(!tokens.contains(&"\u{5982}\u{4f55}\u{6821}\u{9a8c}".to_string()));
        assert!(tokens.contains(&"changed".to_string()));
    }

    #[test]
    fn test_query_aliases_preserve_identifiers_and_add_code_terms() {
        let tokens = tokenize_query(
            "\u{5982}\u{4f55}\u{68c0}\u{67e5} cached \u{7d22}\u{5f15}\u{548c}\u{4f9d}\u{8d56}\u{56fe}",
        );
        assert!(tokens.contains(&"cached".to_string()));
        assert!(tokens.contains(&"index".to_string()));
        assert!(tokens.contains(&"dependency".to_string()));
        assert!(tokens.contains(&"graph".to_string()));
    }

    #[test]
    fn test_query_alias_data_is_well_formed() {
        for line in CJK_QUERY_ALIAS_DATA.lines() {
            let (phrase, aliases) = line.split_once('\t').expect("alias row must contain a tab");
            assert!(!phrase.is_empty());
            assert!(aliases.split(',').all(|alias| !alias.is_empty()));
        }
    }

    #[test]
    fn test_english_concept_alias_expands_query_tokens() {
        // "error handling" shares no surface tokens with try/catch code;
        // the alias row must bridge the lexical channel.
        let tokens = tokenize_query("error handling");
        assert!(tokens.contains(&"try".to_string()));
        assert!(tokens.contains(&"catch".to_string()));
        assert!(tokens.contains(&"exception".to_string()));
    }

    #[test]
    fn test_english_concept_alias_fires_in_natural_wording() {
        // The representative use case: a concept phrase inside a natural
        // question. Five Latin terms must NOT trigger the identifier-rich
        // early return — the phrase match overrides it.
        let tokens = tokenize_query("how is error handling done");
        assert!(tokens.contains(&"try".to_string()));
        assert!(tokens.contains(&"exception".to_string()));
        let tokens = tokenize_query("where is the retry logic for uploads");
        assert!(tokens.contains(&"backoff".to_string()));
        assert!(tokens.contains(&"attempts".to_string()));
    }

    #[test]
    fn test_english_concept_alias_matches_case_insensitive() {
        let tokens = tokenize_query("Error Handling");
        assert!(tokens.contains(&"exception".to_string()));
        let tokens = tokenize_query("Retry Logic");
        assert!(tokens.contains(&"backoff".to_string()));
        let tokens = tokenize_query("Connection Pool");
        assert!(tokens.contains(&"datasource".to_string()));
    }

    #[test]
    fn test_latin_rich_queries_skip_alias_expansion() {
        // Three+ Latin terms already carry their own lexical anchors;
        // the early return must keep them untouched.
        let tokens = tokenize_query("parse_config_file with retries");
        assert!(!tokens.contains(&"backoff".to_string()));
        assert!(tokens.contains(&"parse_config_file".to_string()));
    }

    #[test]
    fn test_cjk_concept_alias_expands_query_tokens() {
        let tokens = tokenize_query("\u{9519}\u{8bef}\u{5904}\u{7406}\u{673a}\u{5236}");
        assert!(tokens.contains(&"try".to_string()));
        assert!(tokens.contains(&"catch".to_string()));
        assert!(tokens.contains(&"exception".to_string()));
        let tokens = tokenize_query("\u{91cd}\u{8bd5}\u{7b56}\u{7565}");
        assert!(tokens.contains(&"backoff".to_string()));
    }

    #[test]
    fn test_semantic_query_projects_english_concepts() {
        let projected = semantic_query("error handling");
        assert!(projected.contains("try"));
        assert!(projected.contains("exception"));
        // Unmatched English queries stay untouched.
        assert_eq!(semantic_query("parse config file"), "parse config file");
    }

    #[test]
    fn test_semantic_query_replaces_ascii_aliases_case_insensitively() {
        // Detection is case-insensitive; the replacement must be too, or
        // "Error Handling" is detected but never actually projected (the
        // phrase is swapped for its alias tokens, same as the CJK side).
        let projected = semantic_query("Error Handling strategy");
        assert!(projected.contains("try"));
        assert!(projected.contains("exception"));
        assert!(projected.contains("strategy"));
        assert!(!projected.contains("Error Handling"));
    }

    #[test]
    fn test_semantic_query_projects_only_known_cjk_terms() {
        assert_eq!(
            semantic_query("如何安装 custom embedding model"),
            "如何安装 custom embedding model"
        );
        assert_eq!(
            semantic_query("如何 custom embedding model，并配置 SEMBLE_MODEL_PATH"),
            "custom embedding model config configuration SEMBLE_MODEL_PATH"
        );
    }

    #[test]
    fn test_architecture_query_detects_mixed_chinese_intent() {
        assert!(is_architecture_query(
            "search \u{5982}\u{4f55}\u{5904}\u{7406}"
        ));
        assert!(!is_architecture_query(
            "MCP search \u{5982}\u{4f55}\u{5904}\u{7406} path filter"
        ));
        assert!(is_architecture_query("how are requests routed?"));
        assert!(!is_architecture_query("filter_low_scores"));
    }

    #[test]
    fn test_focused_query_ignores_short_queries() {
        assert_eq!(
            extract_focused_query("merge attrs override combine_nested"),
            None
        );
    }

    #[test]
    fn test_focused_query_ignores_plain_prose() {
        let prose = "this is a long report about many things that went wrong and \
                     nobody knows what happened here at all folks";
        assert_eq!(extract_focused_query(prose), None);
    }

    #[test]
    fn test_anchor_terms_prefers_structured_identifiers() {
        let issue = concat!(
            "Broken when calling parse_expr twice; ",
            "see src/parser/core.rs and config.option_name. ",
            "The configOptionName field is never reset.",
        );
        let terms = extract_anchor_terms(issue);
        assert!(terms.contains(&"parse_expr".to_string()));
        assert!(terms.contains(&"config.option_name".to_string()));
        assert!(terms.contains(&"configOptionName".to_string()));
        assert!(terms.iter().any(|t| t.ends_with("core.rs")));
    }

    #[test]
    fn test_anchor_terms_dedupes_case_insensitively_and_skips_short() {
        let issue = "uses abc and User_ID plus user_id again";
        let terms = extract_anchor_terms(issue);
        assert_eq!(
            terms
                .iter()
                .filter(|t| t.eq_ignore_ascii_case("user_id"))
                .count(),
            1
        );
        assert!(!terms.iter().any(|t| t == "abc"));
    }

    #[test]
    fn test_focused_query_extracts_title_spans_and_identifiers() {
        let issue = "merge(combine_attrs='override') does not copy attrs\n\n\
                     Long body describing the bug in `xarray/core/merge.py` where \
                     merge_attrs handling keeps a reference instead of copying, see \
                     combine_nested and Dataset.merge for context.";
        let focused = extract_focused_query(issue).expect("issue must produce focused query");
        assert!(focused.starts_with("merge(combine_attrs='override') does not copy attrs"));
        assert!(focused.contains("xarray/core/merge.py"));
        assert!(focused.contains("combine_nested"));
        assert!(focused.contains("Dataset.merge"));
        assert!(focused.len() <= 400 + focused.split_whitespace().count());
    }

    #[test]
    fn test_focused_query_strips_urls_and_domains() {
        let issue = "Support Post aggregation function pow(f1,f2) to cater for square\n\n\
                     See the docs at https://druid.apache.org/docs/latest/querying/post-aggregations.html \
                     and the Math.pow helper in post-aggregations.java for details about it.";
        let focused = extract_focused_query(issue).expect("issue must produce focused query");
        assert!(!focused.contains("druid.apache.org"));
        assert!(!focused.contains("post-aggregations.html"));
        assert!(focused.contains("Math.pow"));
        assert!(focused.contains("aggregations.java"));
    }
}
