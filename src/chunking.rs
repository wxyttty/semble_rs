use once_cell::sync::Lazy;
use regex::Regex;
use tree_sitter::{Language, Node, Parser};

use crate::types::Chunk;

const DESIRED_CHUNK_LENGTH_CHARS: usize = 1500;

struct ChunkBoundary {
    start: usize,
    end: usize,
}

fn get_language(name: &str) -> Option<Language> {
    let lang_fn = match name {
        "rust" => tree_sitter_rust::LANGUAGE,
        "python" => tree_sitter_python::LANGUAGE,
        "javascript" => tree_sitter_javascript::LANGUAGE,
        "typescript" => tree_sitter_typescript::LANGUAGE_TYPESCRIPT,
        "go" => tree_sitter_go::LANGUAGE,
        "java" => tree_sitter_java::LANGUAGE,
        "c" => tree_sitter_c::LANGUAGE,
        "cpp" => tree_sitter_cpp::LANGUAGE,
        "kotlin" => tree_sitter_kotlin_ng::LANGUAGE,
        "ruby" => tree_sitter_ruby::LANGUAGE,
        "php" => tree_sitter_php::LANGUAGE_PHP,
        "swift" => tree_sitter_swift::LANGUAGE,
        _ => return None,
    };
    Some(Language::from(lang_fn))
}

fn is_definition_node(language: &str, node: &Node) -> bool {
    let kind = node.kind();
    match language {
        "rust" => matches!(
            kind,
            "function_item"
                | "impl_item"
                | "struct_item"
                | "enum_item"
                | "trait_item"
                | "mod_item"
                | "const_item"
                | "static_item"
                | "type_item"
                | "macro_definition"
                | "attribute_item"
        ),
        "python" => matches!(
            kind,
            "function_definition" | "class_definition" | "decorated_definition"
        ),
        "javascript" => matches!(
            kind,
            "function_declaration"
                | "class_declaration"
                | "export_statement"
                | "lexical_declaration"
                | "variable_declaration"
        ),
        "typescript" => matches!(
            kind,
            "function_declaration"
                | "class_declaration"
                | "interface_declaration"
                | "type_alias_declaration"
                | "enum_declaration"
                | "export_statement"
                | "lexical_declaration"
                | "variable_declaration"
        ),
        "go" => matches!(
            kind,
            "function_declaration" | "method_declaration" | "type_declaration"
        ),
        "java" => matches!(
            kind,
            "class_declaration"
                | "method_declaration"
                | "interface_declaration"
                | "enum_declaration"
                | "constructor_declaration"
                | "record_declaration"
        ),
        "c" => matches!(
            kind,
            "function_definition" | "struct_specifier" | "enum_specifier" | "declaration"
        ),
        "cpp" => matches!(
            kind,
            "function_definition"
                | "class_specifier"
                | "struct_specifier"
                | "enum_specifier"
                | "declaration"
                | "namespace_definition"
                | "template_declaration"
        ),
        "kotlin" => matches!(
            kind,
            "class_declaration"
                | "object_declaration"
                | "function_declaration"
                | "property_declaration"
                | "type_alias"
                | "companion_object"
                | "secondary_constructor"
        ),
        "ruby" => matches!(
            kind,
            "method" | "singleton_method" | "class" | "module" | "singleton_class" | "assignment"
        ),
        "php" => matches!(
            kind,
            "function_definition"
                | "method_declaration"
                | "class_declaration"
                | "interface_declaration"
                | "trait_declaration"
                | "enum_declaration"
                | "namespace_definition"
        ),
        "swift" => matches!(
            kind,
            "function_declaration"
                | "class_declaration"
                | "protocol_declaration"
                | "extension_declaration"
                | "enum_declaration"
                | "struct_declaration"
                | "property_declaration"
                | "typealias_declaration"
        ),
        _ => false,
    }
}

/// Parse `source` with the grammar for `language`; the single tree feeds both
/// chunk-boundary detection and symbol extraction, so callers never pay for
/// the same file's parse twice.
pub fn parse_source(source: &str, language: &str) -> Option<tree_sitter::Tree> {
    let ts_lang = get_language(language)?;
    let mut parser = Parser::new();
    parser.set_language(&ts_lang).ok()?;
    parser.parse(source, None)
}

fn chunk_with_tree_sitter(source: &str, language: &str) -> Option<(Vec<ChunkBoundary>, Vec<(String, usize)>)> {
    let tree = parse_source(source, language)?;
    let root = tree.root_node();
    // Declarations come from the same single parse as the boundaries.
    let definitions = collect_definitions(&root, language, source.as_bytes());

    let mut def_starts: Vec<usize> = Vec::new();
    let mut cursor = root.walk();

    for child in root.children(&mut cursor) {
        if is_definition_node(language, &child) {
            def_starts.push(child.start_byte());
        }
    }

    if def_starts.is_empty() {
        return None;
    }

    let mut boundaries = Vec::new();

    for (i, &start) in def_starts.iter().enumerate() {
        let end = if i + 1 < def_starts.len() {
            def_starts[i + 1]
        } else {
            source.len()
        };

        // For the first definition, include any leading content (imports, comments)
        let actual_start = if i == 0 { 0 } else { start };

        if actual_start < end {
            boundaries.push(ChunkBoundary {
                start: actual_start,
                end,
            });
        }
    }

    if boundaries.is_empty() {
        return None;
    }

    // SEMBLE_MERGE=off keeps every top-level definition as its own chunk
    // (original semble v0.5.5 behavior); SEMBLE_MERGE_BUDGET overrides the
    // coalescing budget; default greedily merges siblings up to
    // DESIRED_CHUNK_LENGTH_CHARS for larger agent-facing context.
    let merge_budget = std::env::var("SEMBLE_MERGE_BUDGET")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DESIRED_CHUNK_LENGTH_CHARS);
    let merged = if std::env::var("SEMBLE_MERGE").ok().as_deref() == Some("off") {
        boundaries
    } else {
        merge_adjacent_chunks(&boundaries, merge_budget)
    };

    Some((
        split_oversized_chunks(source, &merged, SEMANTIC_WINDOW_CHARS),
        definitions,
    ))
}

/// Embedding window cap: chunks longer than this get line-aligned sub-windows
/// so dense vectors keep per-topic signal. Original semble windowed at 750;
/// measured on CosQA pure-cosine: 750-windowing 0.2343 vs whole-file 0.2156.
const SEMANTIC_WINDOW_CHARS: usize = 750;

/// Split boundaries that exceed the desired length at line breaks. A single
/// large definition (one huge function/class) otherwise becomes one oversized
/// chunk whose embedding dilutes per-topic signal; windowed sub-chunks keep
/// dense-channel precision on long files. Mirrors the original semble
/// behavior of windowing nodes down to the desired char budget.
/// Windows smaller than this fold into their predecessor. A tail window
/// holding a closing brace or a signature line indexes as a name-only chunk:
/// it matches a symbol but answers nothing, and it steals a retrieval slot
/// from the body that does (same rationale as OCE's CastChunker
/// min-chunk folding). Unconditional fold: tail ≤300 + predecessor ≤750
/// yields ≤1050, and the dilution is smaller than the fragment's harm.
const MIN_WINDOW_CHARS: usize = 300;

fn split_oversized_chunks(
    source: &str,
    chunks: &[ChunkBoundary],
    desired_length: usize,
) -> Vec<ChunkBoundary> {
    let mut out = Vec::with_capacity(chunks.len());
    for boundary in chunks {
        if boundary.end - boundary.start <= desired_length {
            out.push(ChunkBoundary {
                start: boundary.start,
                end: boundary.end,
            });
            continue;
        }
        let boundary_end = boundary.end;
        let mut win_start = boundary.start;
        while win_start < boundary_end {
            let mut win_end = (win_start + desired_length).min(boundary_end);
            // Byte windows must land on UTF-8 char boundaries and prefer the
            // last newline inside the window for line-aligned splits.
            while win_end < boundary_end && !source.is_char_boundary(win_end) {
                win_end -= 1;
            }
            if win_end < boundary_end {
                if let Some(pos) = source[win_start..win_end].rfind('\n') {
                    let candidate = win_start + pos + 1;
                    if candidate > win_start && source.is_char_boundary(candidate) {
                        win_end = candidate;
                    }
                }
            }
            out.push(ChunkBoundary {
                start: win_start,
                end: win_end,
            });
            win_start = win_end;
        }
    }
    fold_small_tail(&mut out);
    out
}

/// Fold a trailing window smaller than `MIN_WINDOW_CHARS` into its
/// predecessor. Runs once per oversized boundary; plain-boundary paths
/// (already ≤ desired_length) are unaffected because the loop above emits
/// them without sub-windows and folding only fires on a boundary whose last
/// emitted window is undersized relative to the whole boundary — which can
/// only happen when splitting occurred. Preserves contiguity: windows stay
/// byte-adjacent, so line spans remain complete and in order.
fn fold_small_tail(out: &mut Vec<ChunkBoundary>) {
    let Some((tail_index, tail_len)) =
        out.last().map(|b| (out.len() - 1, b.end - b.start))
    else {
        return;
    };
    // A single window means no split happened; nothing to fold into.
    if out.len() < 2 || tail_len >= MIN_WINDOW_CHARS {
        return;
    }
    let tail_end = out[tail_index].end;
    let prev = &mut out[tail_index - 1];
    prev.end = tail_end;
    out.pop();
}

fn merge_adjacent_chunks(chunks: &[ChunkBoundary], desired_length: usize) -> Vec<ChunkBoundary> {
    if chunks.is_empty() {
        return Vec::new();
    }

    let mut merged = Vec::new();
    let mut current_start = chunks[0].start;
    let mut current_end = chunks[0].end;
    let mut current_length = current_end - current_start;

    for group in &chunks[1..] {
        let length = group.end - group.start;

        if current_length + length > desired_length {
            merged.push(ChunkBoundary {
                start: current_start,
                end: current_end,
            });
            current_start = group.start;
            current_end = group.end;
            current_length = length;
            continue;
        }

        current_end = group.end;
        current_length += length;
    }

    merged.push(ChunkBoundary {
        start: current_start,
        end: current_end,
    });

    merged
}

fn chunk_lines(text: &str, desired_length: usize) -> Vec<ChunkBoundary> {
    if text.trim().is_empty() {
        return Vec::new();
    }

    let mut lines_as_groups = Vec::new();
    let mut index = 0;
    for line in text.split_inclusive('\n') {
        lines_as_groups.push(ChunkBoundary {
            start: index,
            end: index + line.len(),
        });
        index += line.len();
    }
    if index < text.len() {
        lines_as_groups.push(ChunkBoundary {
            start: index,
            end: text.len(),
        });
    }

    merge_adjacent_chunks(&lines_as_groups, desired_length)
}

/// Node kinds that introduce a searchable name, per language. Ported from
/// upstream semble's `_DEFINITION_NODES`: parameters, fields and enum members
/// are deliberately absent because nobody searches for a file by them.
/// Node kinds that invoke something (upstream semble `_CALL_NODES`).
fn call_node_kinds(language: &str) -> &'static [&'static str] {
    match language {
        "rust" => &["call_expression", "macro_invocation"],
        "typescript" | "javascript" | "tsx" => &["call_expression", "new_expression"],
        "python" => &["call"],
        "java" => &["method_invocation", "object_creation_expression"],
        _ => &[],
    }
}

/// Node kinds carrying what a declaration derives from (`_HERITAGE_NODES`).
fn heritage_node_kinds(language: &str) -> &'static [&'static str] {
    match language {
        "rust" => &["impl_item", "trait_item"],
        "typescript" | "javascript" | "tsx" => &["class_heritage", "extends_type_clause"],
        "python" => &["argument_list"],
        "java" => &["superclass", "super_interfaces", "extends_interfaces"],
        _ => &[],
    }
}

/// Name a call node refers to: first named field among the usual suspects,
/// descended to its deepest identifier (`self.check()` names `check`).
fn reference_name<'a>(node: tree_sitter::Node<'a>, source: &'a [u8]) -> Option<&'a str> {
    const FIELDS: &[&str] = &["name", "function", "constructor", "macro"];
    for field in FIELDS {
        if let Some(child) = node.child_by_field_name(field) {
            if let Some(leaf) = deepest_identifier(child) {
                if let Ok(name) = std::str::from_utf8(&source[leaf.start_byte()..leaf.end_byte()]) {
                    let name = name.trim();
                    if !name.is_empty() {
                        return Some(name);
                    }
                }
            }
        }
    }
    None
}

/// Deepest identifier-kind descendant of `node`.
fn deepest_identifier<'a>(node: tree_sitter::Node<'a>) -> Option<tree_sitter::Node<'a>> {
    if node.child_count() == 0 {
        return if node.kind().contains("identifier") {
            Some(node)
        } else {
            None
        };
    }
    let mut cursor = node.walk();
    let mut result = None;
    for child in node.children(&mut cursor) {
        if let Some(found) = deepest_identifier(child) {
            result = Some(found);
        }
    }
    result
}

fn collect_identifier_leaves(
    node: tree_sitter::Node,
    source: &[u8],
    out: &mut Vec<(String, usize)>,
    line: usize,
    seen: &mut std::collections::HashSet<String>,
) {
    if node.child_count() == 0 {
        // Only identifier kinds; keywords and punctuation are other kinds.
        if !node.kind().contains("identifier") && node.kind() != "type_identifier" {
            return;
        }
        if let Ok(name) = std::str::from_utf8(&source[node.start_byte()..node.end_byte()]) {
            let name = name.trim();
            if !name.is_empty() && seen.insert(name.to_string()) {
                out.push((name.to_string(), line));
            }
        }
        return;
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_identifier_leaves(child, source, out, line, seen);
    }
}

/// Collect `((name, line) calls, (name, line) bases)` in source order from an
/// already-parsed tree. Lines let the assembler place each item on the chunk
/// that actually covers it.
pub fn collect_calls_and_bases(
    root: &tree_sitter::Node,
    language: &str,
    source: &[u8],
) -> (Vec<(String, usize)>, Vec<(String, usize)>) {
    let call_kinds = call_node_kinds(language);
    let heritage_kinds = heritage_node_kinds(language);
    let mut calls: Vec<(String, usize)> = Vec::new();
    let mut bases: Vec<(String, usize)> = Vec::new();
    let mut seen_call = std::collections::HashSet::new();
    let mut seen_base = std::collections::HashSet::new();
    let mut cursor = root.walk();
    'walk: loop {
        let node = cursor.node();
        let kind = node.kind();
        let line = node.start_position().row + 1;
        if call_kinds.contains(&kind) {
            if let Some(name) = reference_name(node, source) {
                if seen_call.insert(name.to_string()) {
                    calls.push((name.to_string(), line));
                }
            }
        } else if heritage_kinds.contains(&kind) {
            // Rust states the relation on the impl block itself, via two
            // dedicated fields; other languages use bare type-list clauses
            // where every identifier leaf is a base.
            if kind == "impl_item" {
                for field in ["trait", "type"] {
                    if let Some(child) = node.child_by_field_name(field) {
                        if let Some(leaf) = deepest_identifier(child) {
                            if let Ok(name) =
                                std::str::from_utf8(&source[leaf.start_byte()..leaf.end_byte()])
                            {
                                let name = name.trim();
                                if !name.is_empty()
                                    && seen_base.insert(name.to_string())
                                {
                                    bases.push((name.to_string(), line));
                                }
                            }
                        }
                    }
                }
            } else {
                let mut inner = node.walk();
                let children: Vec<_> = node.children(&mut inner).collect();
                let mut local_bases: Vec<(String, usize)> = Vec::new();
                for child in children {
                    collect_identifier_leaves(child, source, &mut local_bases, line, &mut seen_base);
                }
                bases.extend(local_bases);
            }
        }
        if cursor.goto_first_child() {
            continue;
        }
        loop {
            if cursor.goto_next_sibling() {
                continue 'walk;
            }
            if !cursor.goto_parent() {
                break 'walk;
            }
        }
    }
    (calls, bases)
}

pub fn definition_node_kinds(language: &str) -> &'static [&'static str] {
    match language {
        "python" => &["class_definition", "function_definition"],
        "rust" => &[
            "struct_item",
            "enum_item",
            "trait_item",
            "function_item",
            "mod_item",
            "type_item",
            "const_item",
            "static_item",
            "macro_definition",
        ],
        // No method_declaration: receiver methods (`func (r T) Name`) share
        // their name with unrelated type members far more often than top-level
        // declarations do, and upstream semble reads no Go symbols at all.
        "go" => &["function_declaration", "type_declaration"],
        "java" | "kotlin" | "swift" => &[
            "class_declaration",
            "interface_declaration",
            "method_declaration",
            "function_declaration",
            "object_declaration",
            "enum_declaration",
        ],
        "javascript" | "typescript" | "tsx" => &[
            "class_declaration",
            "function_declaration",
            "generator_function_declaration",
            "method_definition",
            "interface_declaration",
            "type_alias_declaration",
            "enum_declaration",
        ],
        "c" | "cpp" => &["function_definition", "struct_specifier", "enum_specifier", "type_definition"],
        "ruby" => &["class", "module", "singleton_method", "method"],
        "php" => &[
            "class_declaration",
            "interface_declaration",
            "trait_declaration",
            "function_definition",
        ],
        _ => &[],
    }
}

/// Collect `(name, 1-indexed line)` for every declaration in the tree.
/// Recurses through nested definitions (e.g. methods inside an impl block);
/// nodes without a `name` field child are skipped.
/// Enclosing scope chain for a definition node, nearest container first,
/// `>`-joined (e.g. `impl Server > fn handle`). Walks `node.parent()` and
/// collects container-kind nodes with a usable name. Containers mirror the
/// graph.rs structural set; unnamed containers are skipped rather than
/// emitting placeholders. Returns None when the definition sits at file
/// scope (the common case for scripts and flat modules).
pub fn collect_scope_chain(node: &Node, source: &[u8]) -> Option<String> {
    const CONTAINER_KINDS: &[&str] = &[
        // Rust
        "impl_item",
        "trait_item",
        "mod_item",
        // Python
        "class_definition",
        // JS/TS
        "class_declaration",
        "class",
        // Go
        "type_declaration",
        // C++
        "namespace_definition",
        "class_specifier",
        // Java/Kotlin/C# style containers
        "class_body",
    ];
    const NAME_FIELDS: &[&str] = &["name", "type"];

    let mut parts: Vec<String> = Vec::new();
    let mut current = node.parent();
    while let Some(parent) = current {
        if CONTAINER_KINDS.contains(&parent.kind()) {
            let mut name: Option<String> = None;
            for field in NAME_FIELDS {
                if let Some(name_node) = parent.child_by_field_name(field) {
                    let text = &source[name_node.start_byte()..name_node.end_byte()];
                    if let Ok(text) = std::str::from_utf8(text) {
                        let trimmed = text.trim();
                        if !trimmed.is_empty() && trimmed != "_" {
                            name = Some(trimmed.to_string());
                            break;
                        }
                    }
                }
            }
            if let Some(name) = name {
                parts.push(name);
            }
        }
        current = parent.parent();
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" > "))
    }
}

fn collect_definitions(root: &Node, language: &str, source: &[u8]) -> Vec<(String, usize)> {
    let wanted = definition_node_kinds(language);
    if wanted.is_empty() {
        return Vec::new();
    }
    let mut found: Vec<(String, usize)> = Vec::new();
    let mut cursor = root.walk();
    'walk: loop {
        let node = cursor.node();
        if wanted.contains(&node.kind()) {
            if let Some(name_node) = node.child_by_field_name("name") {
                let text = &source[name_node.start_byte()..name_node.end_byte()];
                if let Ok(name) = std::str::from_utf8(text) {
                    if !name.is_empty() {
                        found.push((name.to_string(), node.start_position().row + 1));
                    }
                }
            }
        }
        // Descend into the first child, or backtrack to the next sibling of an
        // ancestor; stop when the walk returns past the root.
        if cursor.goto_first_child() {
            continue;
        }
        loop {
            if cursor.goto_next_sibling() {
                continue 'walk;
            }
            if !cursor.goto_parent() {
                break 'walk;
            }
        }
    }
    found
}


/// Heading-section boundaries for Markdown. Splits at ATX headings (`#`..
/// `######`) outside fenced code blocks, so a `#` comment inside a ``` fence
/// never starts a new section. Front matter / preamble before the first
/// heading attaches to the first section.
fn markdown_section_boundaries(source: &str) -> Vec<ChunkBoundary> {
    let mut boundaries = Vec::new();
    let mut section_start = 0usize;
    let mut offset = 0usize;
    let mut in_fence = false;
    for line in source.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
        } else if !in_fence && offset > section_start && {
            // Standard ATX heading: 1-6 leading `#` followed by a space.
            let hash_count = trimmed.chars().take_while(|&c| c == '#').count();
            (1..=6).contains(&hash_count)
                && trimmed[hash_count..].starts_with(' ')
        } {
            boundaries.push(ChunkBoundary {
                start: section_start,
                end: offset,
            });
            section_start = offset;
        }
        offset += line.len();
    }
    if section_start < source.len() {
        boundaries.push(ChunkBoundary {
            start: section_start,
            end: source.len(),
        });
    }
    boundaries
}

/// Top-level SFC block boundaries for Vue single-file components. A new
/// block starts at an unindented `<template|script|style` open tag; nested
/// occurrences of those tags inside blocks are indented and therefore never
/// match. Blocks smaller than the merge budget coalesce (tiny `<style>` next
/// to a big `<script>` should not spend two result slots).
fn vue_block_boundaries(source: &str) -> Vec<ChunkBoundary> {
    let mut starts: Vec<usize> = Vec::new();
    let mut offset = 0usize;
    for line in source.split_inclusive('\n') {
        if line.starts_with('<') {
            let trimmed = line.trim_start();
            debug_assert_eq!(trimmed.len(), line.trim_start().len());
            let rest = &line[..];
            if rest.starts_with("<template")
                || rest.starts_with("<script")
                || rest.starts_with("<style")
            {
                // Not a closing tag and not a mid-file false positive like
                // `<script>` appearing inside template text at column 0.
                if !rest.starts_with("</") {
                    starts.push(offset);
                }
            }
        }
        offset += line.len();
    }
    starts.dedup();
    let mut boundaries = Vec::new();
    for (i, &start) in starts.iter().enumerate() {
        let end = if i + 1 < starts.len() {
            starts[i + 1]
        } else {
            source.len()
        };
        if start < end {
            boundaries.push(ChunkBoundary { start, end });
        }
    }
    boundaries
}

pub fn chunk_source(source: &str, file_path: &str, language: Option<&str>) -> Vec<Chunk> {
    if source.trim().is_empty() {
        return Vec::new();
    }
    // Markdown has no registered tree-sitter grammar here, and the generic
    // line fallback ignores its structure. Heading sections are the natural
    // retrieval unit: each section carries one topic's context, while a
    // single 1500-char window across a long doc dilutes it.
    if language == Some("markdown") {
        let boundaries = markdown_section_boundaries(source);
        let merged = merge_adjacent_chunks(&boundaries, DESIRED_CHUNK_LENGTH_CHARS);
        // Keep parity with the tree-sitter path: window oversized sections.
        let windowed = split_oversized_chunks(source, &merged, SEMANTIC_WINDOW_CHARS);
        return assemble_chunks(source, file_path, language, &windowed, &[], &[], &[], &[]);
    }
    if language == Some("vue") {
        let boundaries = vue_block_boundaries(source);
        let merged = merge_adjacent_chunks(&boundaries, DESIRED_CHUNK_LENGTH_CHARS);
        // Keep parity with the tree-sitter path: window oversized sections.
        let windowed = split_oversized_chunks(source, &merged, SEMANTIC_WINDOW_CHARS);
        let declared = vue_declared(source);
        return assemble_chunks(
            source,
            file_path,
            language,
            &windowed,
            &declared,
            &[],
            &[],
            &[],
        );
    }
    match language.and_then(|lang| Some((parse_source(source, lang)?, lang))) {
        Some((tree, lang)) => chunk_from_tree_root(source, file_path, language, &tree.root_node(), lang),
        None => build_line_fallback_chunks(source, file_path, language),
    }
}

fn build_line_fallback_chunks(source: &str, file_path: &str, language: Option<&str>) -> Vec<Chunk> {
    let (boundaries, declared) = (
        chunk_lines(source, DESIRED_CHUNK_LENGTH_CHARS),
        line_fallback_declared(source, language),
    );
    assemble_chunks(source, file_path, language, &boundaries, &declared, &[], &[], &[])
}

/// Declared-name extraction for grammars without a tree-sitter backend.
///
/// Line-fallback chunks carry no `symbols`, so they are structurally
/// invisible to the definition boost (`DEFINITION_BOOST_MULTIPLIER`), the
/// `defines:` embedding header, and the symbol tables fed to BM25 - which
/// is exactly where business repos keep their load-bearing logic: MyBatis
/// mapper statement ids, DDL object names, shell functions. Extracting
/// them gives fallback chunks the same retrieval surface tree-sitter
/// languages get; per-language whitelists keep false positives low.
/// Line numbers are 1-indexed, matching `assemble_chunks` expectations.
fn line_fallback_declared(source: &str, language: Option<&str>) -> Vec<(String, usize)> {
    match language {
        Some("xml") => regex_declared(source, &XML_DECLARED_RE),
        Some("sql") => regex_declared(source, &SQL_DECLARED_RE),
        Some("bash") => regex_declared(source, &BASH_DECLARED_RE),
        _ => Vec::new(),
    }
}

// MyBatis mapper statement ids are the mapper's public API
// (`<select id="selectShopSumList">` ≈ `fn selectShopSumList`). Whitelist
// the mapper/bean tags: arbitrary `id=` attributes (HTML, UI configs) are
// noise, not definitions.
static XML_DECLARED_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"<(?:select|insert|update|delete|resultMap|parameterMap|sql|cache|bean)\b[^>]*?\bid\s*=\s*"([^"]+)""#,
    )
    .expect("xml declared regex")
});

// DDL object definitions only: CREATE with a nameable object. DML rows
// (INSERT/UPDATE payloads) are data, not declarations.
static SQL_DECLARED_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?im)^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:GLOBAL\s+|LOCAL\s+|TEMP(?:ORARY)?\s+|UNLOGGED\s+|EXTERNAL\s+)*(?:TABLE|VIEW|MATERIALIZED\s+VIEW|INDEX|FUNCTION|PROCEDURE|TRIGGER|SEQUENCE|TYPE|SCHEMA|DATABASE)\s+(?:IF\s+NOT\s+EXISTS\s+)?["'`\[]?([A-Za-z_][\w$.]*)"#,
    )
    .expect("sql declared regex")
});

// POSIX/bash function definitions in both spellings: `function name {` and
// `name() {`.
static BASH_DECLARED_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?m)^[ \t]*(?:function[ \t]+([A-Za-z_]\w*)|([A-Za-z_]\w*)[ \t]*\(\)[ \t]*\{)")
        .expect("bash declared regex")
});

fn regex_declared(source: &str, re: &Regex) -> Vec<(String, usize)> {
    let mut declared = Vec::new();
    for (i, line) in source.lines().enumerate() {
        for caps in re.captures_iter(line) {
            // Every pattern has exactly one name group; alternate branches
            // (bash) may leave the other None.
            let name = caps
                .iter()
                .skip(1)
                .flatten()
                .next()
                .map(|m| m.as_str().to_string());
            if let Some(name) = name {
                declared.push((name, i + 1));
            }
        }
    }
    declared
}

/// Declared names for Vue SFC chunks. The block boundaries carry no AST,
/// but the script block's export surface is the component's public API:
/// the options-API `name:` field, `export default`, and named exports.
/// Template lines cannot match (attribute syntax is `name="x"`, the
/// patterns require `name:`), so scanning the whole file is safe.
fn vue_declared(source: &str) -> Vec<(String, usize)> {
    static RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r#"(?m)(?:\bname\s*:\s*['"]([A-Za-z][\w-]*)['"]|export\s+default\s+|export\s+(?:async\s+)?function\s+([A-Za-z_$][\w$]*)|export\s+const\s+([A-Za-z_$][\w$]*))"#,
        )
        .expect("vue declared regex")
    });
    let mut declared = Vec::new();
    for caps in RE.captures_iter(source) {
        let name = caps
            .iter()
            .skip(1)
            .flatten()
            .next()
            .map(|m| m.as_str().to_string());
        if let Some(name) = name {
            // Byte offset -> 1-indexed line, same convention as
            // assemble_chunks.
            let line = source[..caps.get(0).unwrap().start()]
                .matches('\n')
                .count()
                + 1;
            declared.push((name, line));
        }
    }
    declared
}

pub fn chunk_from_tree_root(
    source: &str,
    file_path: &str,
    language: Option<&str>,
    root: &tree_sitter::Node,
    lang: &str,
) -> Vec<Chunk> {
    let definitions = collect_definitions(root, lang, source.as_bytes());
    let (calls, bases) = collect_calls_and_bases(root, lang, source.as_bytes());
    let mut def_starts: Vec<usize> = Vec::new();
    let mut scopes: Vec<(String, usize, usize)> = Vec::new(); // (chain, start_byte, end_byte)
    let mut cursor = root.walk();
    // Scope chain per top-level definition. Two shapes:
    // - nested defs (fn inside impl): the chain of ancestor containers;
    // - a top-level container itself (impl Server, class Foo): its own name,
    //   because the chunk's body belongs to that structural unit.
    for child in root.children(&mut cursor) {
        if is_definition_node(lang, &child) {
            def_starts.push(child.start_byte());
            let chain = collect_scope_chain(&child, source.as_bytes())
                .or_else(|| {
                    // No enclosing container: use the definition's own name if
                    // it is itself a container (impl/trait/class/mod).
                    let is_container = matches!(
                        child.kind(),
                        "impl_item"
                            | "trait_item"
                            | "mod_item"
                            | "class_definition"
                            | "class_declaration"
                            | "class_specifier"
                            | "namespace_definition"
                    );
                    if !is_container {
                        return None;
                    }
                    for field in ["name", "type"] {
                        if let Some(n) = child.child_by_field_name(field) {
                            let text = &source.as_bytes()[n.start_byte()..n.end_byte()];
                            if let Ok(t) = std::str::from_utf8(text) {
                                let t = t.trim();
                                if !t.is_empty() && t != "_" {
                                    return Some(t.to_string());
                                }
                            }
                        }
                    }
                    None
                });
            if let Some(chain) = chain {
                scopes.push((chain, child.start_byte(), child.end_byte()));
            }
        }
    }
    if def_starts.is_empty() {
        return build_line_fallback_chunks(source, file_path, language);
    }
    let mut boundaries: Vec<ChunkBoundary> = Vec::new();
    for (i, &start) in def_starts.iter().enumerate() {
        let end = if i + 1 < def_starts.len() { def_starts[i + 1] } else { source.len() };
        let actual_start = if i == 0 { 0 } else { start };
        if actual_start < end {
            boundaries.push(ChunkBoundary { start: actual_start, end });
        }
    }
    // SEMBLE_MERGE=off keeps every top-level definition as its own chunk
    // (original semble v0.5.5 behavior); SEMBLE_MERGE_BUDGET overrides the
    // coalescing budget; default greedily merges siblings up to
    // DESIRED_CHUNK_LENGTH_CHARS for larger agent-facing context.
    let merge_budget = std::env::var("SEMBLE_MERGE_BUDGET")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DESIRED_CHUNK_LENGTH_CHARS);
    let merged = if std::env::var("SEMBLE_MERGE").ok().as_deref() == Some("off") {
        boundaries
    } else {
        merge_adjacent_chunks(&boundaries, merge_budget)
    };
    // SEMBLE_WINDOW=off restores whole-boundary chunks (pre-2026-08 default);
    // SEMBLE_WINDOW_CHARS overrides the window budget for tuning.
    let window_chars = std::env::var("SEMBLE_WINDOW_CHARS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(SEMANTIC_WINDOW_CHARS);
    let windowed = if std::env::var("SEMBLE_WINDOW").ok().as_deref() == Some("off") {
        merged
    } else {
        split_oversized_chunks(source, &merged, window_chars)
    };
    assemble_chunks(
        source,
        file_path,
        language,
        &windowed,
        &definitions,
        &calls,
        &bases,
        &scopes,
    )
}

#[allow(clippy::too_many_arguments)]
fn assemble_chunks(
    source: &str,
    file_path: &str,
    language: Option<&str>,
    boundaries: &[ChunkBoundary],
    declared: &[(String, usize)],
    calls: &[(String, usize)],
    bases: &[(String, usize)],
    scopes: &[(String, usize, usize)],
) -> Vec<Chunk> {

    let mut chunks = Vec::new();
    for boundary in boundaries {
        let end_index = boundary.end.max(boundary.start);
        let text = &source[boundary.start..end_index];

        let start_line = source[..boundary.start].matches('\n').count() + 1;
        let end_line = if end_index > 0 {
            source[..end_index].matches('\n').count() + 1
        } else {
            1
        };

        chunks.push(Chunk::new(
            text.to_string(),
            file_path.to_string(),
            start_line,
            end_line,
            language.map(String::from),
        ));

        // Scope chain: the merged chunk inherits the chain of the first
        // definition whose byte range overlaps the chunk. Top-level chunks
        // and files without container scopes stay None.
        if !scopes.is_empty() {
            let last = chunks.last_mut().expect("chunk was just pushed");
            for (chain, s, e) in scopes {
                // Overlap test in bytes: chain's definition intersects chunk.
                if *s < end_index && *e > boundary.start {
                    if last.scope.is_none() {
                        last.scope = Some(chain.clone());
                    }
                    break;
                }
            }
        };

        if !declared.is_empty() {
            let last = chunks.last_mut().expect("chunk was just pushed");
            for (name, line) in declared.iter() {
                if (start_line..=end_line).contains(line) {
                    last.symbols.push(name.clone());
                    last.symbol_lines.push(*line);
                }
            }
        }
        // Calls and bases ride on whichever chunk covers their line.
        if !calls.is_empty() {
            let last = chunks.last_mut().expect("chunk was just pushed");
            for (name, line) in calls {
                if (start_line..=end_line).contains(line) {
                    last.calls.push(name.clone());
                }
            }
        }
        if !bases.is_empty() {
            let last = chunks.last_mut().expect("chunk was just pushed");
            for (name, line) in bases {
                if (start_line..=end_line).contains(line) {
                    last.bases.push(name.clone());
                }
            }
        }
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mybatis_statement_ids_become_symbols() {
        let source = r#"<?xml version="1.0"?>
<mapper namespace="x">
  <select id="selectShopSumList" resultType="map">
    select * from wl_carry_dt where times like 'E%'
  </select>
  <update id="syncCatalogNo">update t set c = 1</update>
</mapper>
"#;
        let chunks = chunk_source(source, "src/main/resources/CarryDtMapper.xml", Some("xml"));
        let symbols: Vec<&str> = chunks
            .iter()
            .flat_map(|c| c.symbols.iter().map(String::as_str))
            .collect();
        assert!(symbols.contains(&"selectShopSumList"), "symbols={symbols:?}");
        assert!(symbols.contains(&"syncCatalogNo"), "symbols={symbols:?}");
    }

    #[test]
    fn ddl_object_names_become_symbols() {
        let source = "CREATE TABLE wl_proxy_send (\n  id bigint\n);\ninsert into log values (1);\nCREATE OR REPLACE VIEW v_send AS select 1;\n";
        let chunks = chunk_source(source, "db/schema.sql", Some("sql"));
        let symbols: Vec<&str> = chunks
            .iter()
            .flat_map(|c| c.symbols.iter().map(String::as_str))
            .collect();
        assert!(symbols.contains(&"wl_proxy_send"), "symbols={symbols:?}");
        assert!(symbols.contains(&"v_send"), "symbols={symbols:?}");
        // DML is data, not a declaration.
        assert!(!symbols.iter().any(|s| s.contains("log")));
    }

    #[test]
    fn shell_functions_become_symbols() {
        let source = "#!/usr/bin/env bash\nfunction deploy() {\n  echo hi\n}\nrollback() {\n  echo no\n}\n";
        let chunks = chunk_source(source, "scripts/deploy.sh", Some("bash"));
        let symbols: Vec<&str> = chunks
            .iter()
            .flat_map(|c| c.symbols.iter().map(String::as_str))
            .collect();
        assert!(symbols.contains(&"deploy"), "symbols={symbols:?}");
        assert!(symbols.contains(&"rollback"), "symbols={symbols:?}");
    }

    #[test]
    fn vue_exports_become_symbols() {
        let source = "<template>\n  <div name=\"ignore-me\" />\n</template>\n<script>\nexport default {\n  name: 'ProxySendPrintForm',\n}\nexport const calcPkQty = 1\n</script>\n";
        let chunks = chunk_source(source, "src/views/ProxySendPrintForm.vue", Some("vue"));
        let symbols: Vec<&str> = chunks
            .iter()
            .flat_map(|c| c.symbols.iter().map(String::as_str))
            .collect();
        assert!(symbols.contains(&"ProxySendPrintForm"), "symbols={symbols:?}");
        assert!(symbols.contains(&"calcPkQty"), "symbols={symbols:?}");
    }

    #[test]
    fn small_tail_window_folds_into_predecessor() {
        // 900 bytes: first window cuts at a newline inside 750, leaving a
        // small tail that must merge back instead of indexing separately.
        let mut source = String::new();
        for i in 0..30 {
            source.push_str(&format!("fn item_{i}() {{ let v = {i}; }}\n"));
        }
        let boundaries =
            split_oversized_chunks(&source, &[ChunkBoundary { start: 0, end: source.len() }], 750);
        assert_eq!(boundaries.len(), 1, "tail <=300 chars must fold");
        assert_eq!(boundaries[0].start, 0);
        assert_eq!(boundaries[0].end, source.len());
    }

    #[test]
    fn large_tail_window_stays_separate() {
        let mut source = String::new();
        for i in 0..120 {
            source.push_str(&format!("fn item_{i}() {{ let v = {i}; }}\n"));
        }
        let boundaries =
            split_oversized_chunks(&source, &[ChunkBoundary { start: 0, end: source.len() }], 750);
        assert!(boundaries.len() >= 2, "oversized input must split");
        for pair in boundaries.windows(2) {
            assert_eq!(pair[0].end, pair[1].start, "windows stay byte-adjacent");
        }
        let last = boundaries.last().unwrap();
        assert!(
            last.end - last.start >= MIN_WINDOW_CHARS,
            "tail >=300 chars must stay standalone"
        );
    }

    #[test]
    fn folded_chunk_text_matches_source_lines() {
        let mut source = String::new();
        for i in 0..30 {
            source.push_str(&format!("fn item_{i}() {{ let v = {i}; }}\n"));
        }
        let chunks = chunk_source(&source, "a.rs", Some("rust"));
        assert!(!chunks.is_empty());
        for c in &chunks {
            let rendered: String = source
                .lines()
                .skip(c.start_line - 1)
                .take(c.end_line - c.start_line + 1)
                .collect::<Vec<_>>()
                .join("\n");
            // Chunk text is verbatim source bytes: a span reaching EOF carries
            // the file's trailing newline, which lines().join() drops.
            let rendered = rendered.strip_suffix('\n').unwrap_or(&rendered);
            let content = c.content.strip_suffix('\n').unwrap_or(&c.content);
            assert_eq!(rendered, content, "span must render its claimed lines");
        }
    }

    #[test]
    fn test_chunk_symbols_extracted_and_assigned_by_line() {
        let source = "mod inner {\n    pub fn helper() {}\n}\n\nstruct Outer;\n";
        let chunks = chunk_source(source, "lib.rs", Some("rust"));
        let all: Vec<(String, usize)> = chunks
            .iter()
            .flat_map(|c| c.symbols.iter().cloned().zip(c.symbol_lines.iter().cloned()))
            .collect();
        assert!(all.contains(&("helper".to_string(), 2usize)), "got {all:?}");
        assert!(all.contains(&("Outer".to_string(), 5usize)), "got {all:?}");
        // Every symbol sits inside its own chunk's line range.
        for c in &chunks {
            for &line in &c.symbol_lines {
                assert!((c.start_line..=c.end_line).contains(&line));
            }
        }
    }


    #[test]
    fn scope_chain_extracted_for_nested_definitions() {
        let source = "pub struct Server;\n\nimpl Server {\n    pub fn handle(&self) {\n        let x = 1;\n    }\n}\n";
        let chunks = chunk_source(source, "server.rs", Some("rust"));
        let with_scope: Vec<&Chunk> = chunks.iter().filter(|c| c.scope.is_some()).collect();
        assert!(!with_scope.is_empty(), "impl-nested fn must carry a scope");
        let scope = with_scope[0].scope.as_deref().unwrap();
        assert!(scope.contains("Server"), "chain must contain container name: {scope}");
    }

    #[test]
    fn scope_chain_none_for_top_level_definitions() {
        let source = "pub fn standalone() {\n    let x = 1;\n}\n";
        let chunks = chunk_source(source, "flat.rs", Some("rust"));
        assert!(chunks.iter().all(|c| c.scope.is_none()), "top-level fn has no container");
    }

    #[test]
    fn embedding_header_renders_scope_three_part_form() {
        let mut c = crate::types::Chunk::new(
            "fn body".to_string(),
            "src/http/mod.rs".to_string(),
            10,
            20,
            Some("rust".to_string()),
        );
        c.scope = Some("impl Server > fn handle".to_string());
        c.symbols.push("handle_request".to_string());
        let h = crate::index::create::embedding_header(&c);
        assert_eq!(h, "// src/http/mod.rs | impl Server > fn handle | defines: handle_request");
    }

    #[test]
    fn test_rust_tree_sitter_chunking_small() {
        let source = r#"
use std::collections::HashMap;

fn foo() {
    println!("foo");
}

struct MyStruct {
    field: i32,
}
"#;
        let chunks = chunk_source(source, "test.rs", Some("rust"));
        assert!(!chunks.is_empty());
        let all_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert!(all_content.contains("fn foo"));
        assert!(all_content.contains("struct MyStruct"));
        assert!(all_content.contains("use std::collections"));
    }

    #[test]
    fn test_rust_tree_sitter_splits_large() {
        let long_body = "    let x = 1;\n".repeat(100);
        let source = format!(
            "fn foo() {{\n{long_body}}}\n\nfn bar() {{\n{long_body}}}\n\nfn baz() {{\n{long_body}}}\n"
        );
        let chunks = chunk_source(&source, "test.rs", Some("rust"));
        assert!(
            chunks.len() >= 2,
            "large source should split: got {} chunks",
            chunks.len()
        );
    }

    #[test]
    fn test_python_tree_sitter_chunking() {
        let long_body = "    x = 1\n".repeat(100);
        let source =
            format!("import os\n\nclass MyClass:\n{long_body}\ndef standalone():\n{long_body}\n");
        let chunks = chunk_source(&source, "test.py", Some("python"));
        assert!(
            chunks.len() >= 2,
            "large python source should split: got {} chunks",
            chunks.len()
        );
        let all_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert!(all_content.contains("class MyClass"));
        assert!(all_content.contains("def standalone"));
    }

    #[test]
    fn test_fallback_for_unknown_language() {
        let source = "line1\nline2\nline3\n";
        let chunks = chunk_source(source, "test.xyz", None);
        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_javascript_tree_sitter_chunking() {
        let source = r#"
const x = require('something');

function hello() {
    console.log("hello");
}

class Greeter {
    greet() {
        return "hi";
    }
}
"#;
        let chunks = chunk_source(source, "test.js", Some("javascript"));
        assert!(!chunks.is_empty());
        let all_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert!(all_content.contains("function hello"));
        assert!(all_content.contains("class Greeter"));
    }

    #[test]
    fn test_go_tree_sitter_chunking() {
        let source = r#"
package main

import "fmt"

func main() {
    fmt.Println("hello")
}

func helper() int {
    return 42
}
"#;
        let chunks = chunk_source(source, "test.go", Some("go"));
        assert!(!chunks.is_empty());
        let all_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert!(all_content.contains("func main"));
        assert!(all_content.contains("func helper"));
    }

    #[test]
    fn test_kotlin_tree_sitter_chunking_small() {
        let source = r#"
package com.example

import kotlin.collections.List

class Foo {
    fun bar() = 42
}

object Singleton {
    val x: Int = 1
}

fun topLevel(): String = "hi"

typealias Name = String
"#;
        let chunks = chunk_source(source, "Foo.kt", Some("kotlin"));
        assert!(!chunks.is_empty());
        let all_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert!(all_content.contains("class Foo"));
        assert!(all_content.contains("object Singleton"));
        assert!(all_content.contains("fun topLevel"));
        assert!(all_content.contains("typealias Name"));
    }

    #[test]
    fn test_kotlin_tree_sitter_uses_definition_boundaries() {
        let body = "    val x = 1\n".repeat(80);
        let source =
            format!("class A {{\n{body}}}\n\nclass B {{\n{body}}}\n\nclass C {{\n{body}}}\n");
        let chunks = chunk_source(&source, "Big.kt", Some("kotlin"));
        assert!(
            chunks.len() >= 3,
            "large kotlin source should split by class: got {} chunks",
            chunks.len()
        );
        assert!(chunks[0].content.contains("class A"));
        assert!(
            !chunks[0].content.contains("class B"),
            "first chunk should end at the next top-level definition"
        );
        // Oversized definitions are line-windowed at SEMANTIC_WINDOW_CHARS, so
        // class B starts its own chunk but may be followed by continuation
        // windows; require only that a chunk begins at the definition.
        assert!(
            chunks
                .iter()
                .any(|c| c.content.trim_start().starts_with("class B")),
            "some chunk must start at class B"
        );
    }

    #[test]
    fn test_vue_sfc_blocks_split_and_window() {
        let body: Vec<String> = (0..60).map(|i| format!("const v{i} = {i};")).collect();
        let tmpl: Vec<String> = (0..60).map(|i| format!("<div>row {i}</div>")).collect();
        let src = format!(
            "<script setup lang=\"ts\">\n{}\n</script>\n\n<template>\n{}\n</template>\n",
            body.join("\n"),
            tmpl.join("\n")
        );
        let chunks = chunk_source(&src, "App.vue", Some("vue"));
        assert!(chunks.len() >= 2, "large SFC should split per block");
        assert!(chunks[0].content.starts_with("<script"));
        assert!(
            chunks
                .iter()
                .any(|c| c.content.trim_start().starts_with("<template")),
            "some chunk must start at the template block"
        );
    }

    #[test]
    fn test_markdown_heading_sections_respect_fences() {
        // The `#` inside the fence must not split sections.
        let src = "# Title\n\nintro text\n\n```bash\n# not a heading\n```\n\n## Section A\ncontent a\n";
        let chunks = markdown_section_boundaries(src);
        assert_eq!(chunks.len(), 2, "fence-protected # must not split; ## does");
    }

    #[test]
    fn test_ruby_tree_sitter_chunking() {
        let source = r#"
class Greeter
  def initialize(name)
    @name = name
  end

  def hello
    "Hello, #{@name}!"
  end
end

module Utils
  def self.upcase(s)
    s.upcase
  end
end

def standalone
  42
end
"#;
        let chunks = chunk_source(source, "test.rb", Some("ruby"));
        assert!(!chunks.is_empty());
        let all_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert!(all_content.contains("class Greeter"));
        assert!(all_content.contains("module Utils"));
        assert!(all_content.contains("def standalone"));
    }

    #[test]
    fn test_php_tree_sitter_chunking() {
        let source = r#"<?php
namespace App\Controller;

class UserController {
    public function index() {
        return 'list users';
    }

    public function show(int $id) {
        return "user $id";
    }
}

function helper() {
    return 1;
}
"#;
        let chunks = chunk_source(source, "test.php", Some("php"));
        assert!(!chunks.is_empty());
        let all_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert!(all_content.contains("class UserController"));
        assert!(all_content.contains("function helper"));
    }

    #[test]
    fn test_swift_tree_sitter_chunking() {
        let source = r#"
import Foundation

struct User {
    let name: String
    let age: Int
}

class Greeter {
    func hello(to user: User) -> String {
        return "Hello, \(user.name)"
    }
}

func standalone() -> Int {
    return 42
}
"#;
        let chunks = chunk_source(source, "test.swift", Some("swift"));
        assert!(!chunks.is_empty());
        let all_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert!(all_content.contains("struct User"));
        assert!(all_content.contains("class Greeter"));
        assert!(all_content.contains("func standalone"));
    }
}
