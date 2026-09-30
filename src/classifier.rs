//! Heuristic query-intent classifier (OCE `classifier.rs` parity).
//!
//! semble_rs's intent signals were scattered: `is_symbol_query` (boosting),
//! `query_looks_broad` / `query_wants_structure` (search), `meta_intent_query`
//! / `artifact_intent_extensions` (penalties), `resolve_alpha` (weighting) —
//! each classifying the same query independently. This module is the shared
//! classification layer: one six-way intent enum plus the anchor/verb regexes
//! OCE shipped, so future dispatch sites read one verdict instead of
//! re-deriving their own. OCE's seventh category (Compound — multi-facet
//! queries) is deliberately omitted: semble_rs has no compound-query
//! dispatch to feed yet; add it when a consumer exists.
//!
//! Adoption is deliberately incremental: only the sites that can switch
//! without behavior change consume it first. The scattered heuristics stay
//! until each is individually measured against the regression gate.
//!
//! Decision priority (OCE-aligned):
//! 1. Symbol anchor present (backticks / snake_case / `::` / multi-word
//!    camelCase / `$`-prefixed / ALL-CAPS abbreviation next to a definition
//!    context word):
//!    - call-chain verb outside backticks → CallChain
//!    - reference verb outside backticks → Reference
//!    - otherwise → Symbol
//! 2. No symbol anchor: filename token (with extension) or generic path
//!    words (non-feature) → Path; overview words → Overview; else Feature.

use once_cell::sync::Lazy;
use regex::Regex;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Intent {
    /// Symbol definition lookup: where is this function/type defined.
    Symbol,
    /// Call-chain analysis: how does the frontend call this backend command.
    CallChain,
    /// Reference analysis: where is this symbol used.
    Reference,
    /// Path lookup: which file is this config/document.
    Path,
    /// Feature implementation: where does this feature live.
    Feature,
    /// Architecture/mechanism overview: how is this subsystem implemented.
    Overview,
}

impl Intent {
    pub fn as_str(self) -> &'static str {
        match self {
            Intent::Symbol => "symbol",
            Intent::CallChain => "call_chain",
            Intent::Reference => "reference",
            Intent::Path => "path",
            Intent::Feature => "feature",
            Intent::Overview => "overview",
        }
    }
}

/// Symbol anchors: backtick-wrapped, snake_case, `::`-qualified.
static SYMBOL_ANCHOR_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"`[^`]+`|[a-z][a-z0-9]*_[a-z0-9_]+|\w+::\w+").unwrap());

/// Multi-word camelCase (RequestContext, SecureCookieSessionInterface) and
/// `$`-prefixed (jQuery) identifiers are symbol signals on their own; they do
/// not appear in pure path queries. Single-word camel (Flask, Python — proper
/// nouns) is deliberately not a symbol signal.
static CAMEL_SYMBOL_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+|\$[A-Za-z][A-Za-z0-9]+").unwrap());

/// ALL-CAPS abbreviation + adjacent symbol-context word: abbreviations (XHR,
/// HTTP, API, README, PEP) are too common in prose, so they only count next
/// to a definition/class/call context word within 6 characters
/// ("XHR 三种调用" ✓, "核心 API）是哪个文件" ✗).
static ABBR_SYMBOL_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"\b[A-Z]{2,}[A-Z0-9]*\b[^\w]{0,6}(定义|实现|继承|调用|引用|声明|接口|结构体|函数|方法|字段|属性|枚举|类)",
    )
    .unwrap()
});

/// Filename token with an extension (config.json / lib.rs): a strong
/// "find the file" structural signal. The extension's first char must be a
/// letter so version numbers like 3.13 do not read as filenames.
static FILENAME_TOKEN_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"[A-Za-z0-9_\-]+\.[A-Za-z][A-Za-z0-9]{0,7}").unwrap());

static BACKTICKS_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"`[^`]+`").unwrap());

const CALL_VERBS: &[&str] = &[
    "调用",
    "触发",
    "执行",
    "从",
    "到",
    "路径",
    "流程",
    "完整",
    "如何被",
    "如何从",
    "call",
    "invoke",
    "trigger",
    "execute",
    "from",
    "to",
    "path",
    "flow",
    "pipeline",
];

const REFERENCE_VERBS: &[&str] = &[
    "使用", "引用", "导入", "依赖", "消费", "接收", "use", "import", "depend", "consume", "receive",
];

const OVERVIEW_KEYWORDS: &[&str] = &[
    "架构",
    "实现",
    "事件处理",
    "状态管理",
    "调度",
    "机制",
    "流程",
    "architecture",
    "implementation",
    "event handling",
    "state management",
    "scheduling",
    "dispatch",
    "mechanism",
    "workflow",
];

const PATH_KEYWORDS: &[&str] = &[
    "文件",
    "配置",
    "在哪里",
    "在哪",
    "哪个文件",
    "翻译文件",
    "依赖",
    "file",
    "config",
    "where",
    "location",
    "dependency",
];

const FEATURE_MARKERS: &[&str] = &[
    "功能",
    "实现",
    "逻辑",
    "代码",
    "机制",
    "策略",
    "如何",
    "怎样",
    "怎么",
    "feature",
    "implement",
    "implementation",
    "logic",
    "code",
    "mechanism",
    "strategy",
    "behavior",
    "how",
];

/// English (ASCII) terms match with a prefix word boundary: avoids substring
/// false hits (how hitting show, file hitting profile) while covering word
/// forms. CJK has no word boundaries, so it matches as a substring.
fn terms_pattern(terms: &[&str]) -> Regex {
    let parts: Vec<String> = terms
        .iter()
        .map(|t| {
            if t.is_ascii() {
                format!(r"\b{}", regex::escape(t))
            } else {
                regex::escape(t)
            }
        })
        .collect();
    Regex::new(&parts.join("|")).unwrap()
}

static CALL_VERBS_RE: Lazy<Regex> = Lazy::new(|| terms_pattern(CALL_VERBS));

static REFERENCE_VERBS_RE: Lazy<Regex> = Lazy::new(|| terms_pattern(REFERENCE_VERBS));

static OVERVIEW_KEYWORDS_RE: Lazy<Regex> = Lazy::new(|| terms_pattern(OVERVIEW_KEYWORDS));

static PATH_KEYWORDS_RE: Lazy<Regex> = Lazy::new(|| terms_pattern(PATH_KEYWORDS));

static FEATURE_MARKERS_RE: Lazy<Regex> = Lazy::new(|| terms_pattern(FEATURE_MARKERS));

/// Classify a query into one of the seven intents. See the module docs for
/// the decision priority.
pub fn classify_query_intent(query: &str) -> Intent {
    let query_lower = query.to_lowercase();
    let has_symbol = SYMBOL_ANCHOR_RE.is_match(query)
        || CAMEL_SYMBOL_RE.is_match(query)
        || ABBR_SYMBOL_RE.is_match(query);

    // Branch 1: symbol anchor present.
    if has_symbol {
        // Strip backticked spans first: a verb inside the symbol name
        // (`invoke_handler`) must not trigger the call-chain verdict.
        let text_outside_backticks = BACKTICKS_RE.replace_all(&query_lower, "");

        if CALL_VERBS_RE.is_match(&text_outside_backticks) {
            return Intent::CallChain;
        }
        if REFERENCE_VERBS_RE.is_match(&text_outside_backticks) {
            return Intent::Reference;
        }
        return Intent::Symbol;
    }

    // Branch 2: no symbol anchor. Structural signals decide; no tech-stack
    // enumeration.
    let has_path_kw = PATH_KEYWORDS_RE.is_match(&query_lower);
    let has_feature_marker = FEATURE_MARKERS_RE.is_match(&query_lower);

    if FILENAME_TOKEN_RE.is_match(query) {
        return Intent::Path;
    }
    if has_path_kw && !has_feature_marker {
        return Intent::Path;
    }
    if OVERVIEW_KEYWORDS_RE.is_match(&query_lower) {
        return Intent::Overview;
    }
    Intent::Feature
}

/// Whether the query contains a code identifier (backticks / snake_case /
/// `::`-qualified). Compatibility wrapper over the anchor regex.
pub fn has_code_identifier(query: &str) -> bool {
    SYMBOL_ANCHOR_RE.is_match(query)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbol_intent_with_backticks() {
        assert_eq!(
            classify_query_intent("`parse_config` 函数在哪里定义？"),
            Intent::Symbol
        );
    }

    #[test]
    fn call_chain_intent() {
        assert_eq!(
            classify_query_intent("前端如何调用后端的 `parse_config`？"),
            Intent::CallChain
        );
    }

    #[test]
    fn path_intent_for_filename_token() {
        assert_eq!(classify_query_intent("config.json 在哪里？"), Intent::Path);
    }

    #[test]
    fn symbol_beats_extension_token() {
        // Symbol first: an extension token does not re-route to PATH.
        assert_eq!(
            classify_query_intent("`parse_config` 在 server.py 中注册了哪些路由？"),
            Intent::Symbol
        );
    }

    #[test]
    fn feature_default() {
        assert_eq!(classify_query_intent("登录功能是怎么做的"), Intent::Feature);
    }

    #[test]
    fn verb_inside_backticks_does_not_trigger_call_chain() {
        // invoke inside invoke_handler must not fire the call-chain verbs.
        assert_eq!(
            classify_query_intent("`invoke_handler` 是什么"),
            Intent::Symbol
        );
    }

    #[test]
    fn camel_and_abbr_symbol_anchors() {
        // Multi-word camel → Symbol.
        assert_eq!(
            classify_query_intent("RequestContext（请求上下文）类定义在哪个文件？"),
            Intent::Symbol
        );
        // Single-word camel proper noun without adjacent context → not a
        // symbol query (stays Path/Feature).
        assert_ne!(
            classify_query_intent("Flask 项目的 Python 包配置文件在哪里？"),
            Intent::Symbol
        );
        // ALL-CAPS abbreviation without adjacent context word → not symbol.
        assert_ne!(
            classify_query_intent("项目顶层的 README 说明文件是哪个？"),
            Intent::Symbol
        );
    }

    #[test]
    fn overview_intent() {
        assert_eq!(
            classify_query_intent("how is the dispatch mechanism organized"),
            Intent::Overview
        );
        assert_eq!(
            classify_query_intent("整体架构是什么风格"),
            Intent::Overview
        );
    }

    #[test]
    fn english_symbol_queries() {
        // snake_case anchor → Symbol.
        assert_eq!(
            classify_query_intent("where is parse_config defined"),
            Intent::Symbol
        );
        // Multi-word camel → Symbol.
        assert_eq!(
            classify_query_intent("RequestContext usage"),
            Intent::Symbol
        );
        // No anchor, no path words → Feature.
        assert_eq!(
            classify_query_intent("how is authentication handled"),
            Intent::Feature
        );
    }

    #[test]
    fn reference_intent() {
        assert_eq!(
            classify_query_intent("who imports `parse_config`"),
            Intent::Reference
        );
    }

    #[test]
    fn has_code_identifier_wrapper() {
        assert!(has_code_identifier("see `parse_config` here"));
        assert!(has_code_identifier("call delete_profile"));
        assert!(!has_code_identifier("how is login handled"));
    }
}
