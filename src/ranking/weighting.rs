use crate::classifier::{self, Intent};
use crate::ranking::boosting::is_symbol_query;
use crate::tokens::{contains_cjk, is_architecture_query};

const ALPHA_SYMBOL: f64 = 0.3;
const ALPHA_NL: f64 = 0.5;
const ALPHA_ARCHITECTURE: f64 = 0.65;

/// Identifier-anchored query: the whole query is one identifier, OR the
/// shared classifier reads a Symbol intent (anchor present, no call-chain /
/// reference verb). OCE's strategy table routes Symbol queries lexical-first;
/// semble_rs previously only recognized the whole-query-identifier shape, so
/// "ZodError structure and issue formatting" (identifier + prose) rode the
/// natural-language weight and diluted the exact lexical evidence.
fn symbol_anchored(query: &str) -> bool {
    is_symbol_query(query)
        || classifier::classify_query_intent(query) == Intent::Symbol
}

pub fn resolve_alpha(query: &str, alpha: Option<f64>) -> f64 {
    if let Some(a) = alpha {
        return a;
    }
    // Tuning/diagnosis knob: force the semantic weight without editing callers.
    if let Ok(s) = std::env::var("SEMBLE_ALPHA") {
        if let Ok(a) = s.parse::<f64>() {
            return a.clamp(0.0, 1.0);
        }
    }
    if symbol_anchored(query) {
        ALPHA_SYMBOL
    } else if contains_cjk(query) {
        // Code models already map mixed Chinese/English queries into the code
        // vector space. Keep lexical and semantic evidence balanced; treating
        // Chinese question markers as architecture intent overweights dense
        // scores for otherwise identifier-rich queries.
        ALPHA_NL
    } else if is_architecture_query(query) {
        // Architecture questions tend to describe behavior rather than exact
        // identifiers; semantic similarity is a stronger first-stage signal
        // than lexical overlap for these queries.
        ALPHA_ARCHITECTURE
    } else {
        ALPHA_NL
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_alpha_wins_over_query_classification() {
        assert_eq!(resolve_alpha("How are requests routed?", Some(0.2)), 0.2);
    }

    #[test]
    fn architecture_questions_use_semantic_weight() {
        assert_eq!(
            resolve_alpha("how are requests routed?", None),
            ALPHA_ARCHITECTURE
        );
    }

    #[test]
    fn symbols_keep_lexical_weight() {
        assert_eq!(resolve_alpha("RequestRouter", None), ALPHA_SYMBOL);
    }

    #[test]
    fn mixed_chinese_architecture_queries_keep_balanced_weight() {
        assert_eq!(
            resolve_alpha(
                "MCP search \u{5982}\u{4f55}\u{5904}\u{7406} path filter",
                None
            ),
            ALPHA_NL
        );
    }

    #[test]
    fn mixed_chinese_natural_language_queries_keep_balanced_weight() {
        assert_eq!(
            resolve_alpha(
                "\u{68c0}\u{67e5} cached \u{7d22}\u{5f15}\u{548c}\u{4f9d}\u{8d56}\u{56fe}",
                None,
            ),
            ALPHA_NL
        );
    }
}
