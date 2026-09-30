<!-- Keywords: code search, semantic code search, AI agent, LLM, BM25, embeddings, tree-sitter, AST, dependency graph, impact analysis, Rust, CLI, Claude Code, Codex, Cursor, grep replacement, token reduction, potion-code, model2vec, hybrid search, RRF, build output digest, CI log compression, korean code search, 한글 코드 검색 -->

<h2 align="center"> semble_rs<br/> Fast and Accurate Code Search for Agents — in Rust<br/> <sub>Replaces grep / cat / read / ls for code discovery, and compresses build & CI output. Up to <b>-99%</b> tokens.</sub> </h2>

<div align="center">

<p> <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a> <a href="https://www.rust-lang.org"><img src="https://img.shields.io/badge/rust-1.75%2B-orange.svg" alt="Rust"></a> <img src="https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-blue.svg" alt="Platform"> <a href="#benchmarks"><img src="https://img.shields.io/badge/agent%20tokens-up%20to%20--99%25-brightgreen.svg" alt="Token savings"></a> <a href="./README.ko.md"><img src="https://img.shields.io/badge/%ED%95%9C%EA%B5%AD%EC%96%B4-README.ko.md-blue.svg" alt="한국어"></a> </p>

<p> <a href="#quickstart">Quickstart</a> • <a href="#search">Search</a> • <a href="#tree">Tree</a> • <a href="#digest">Digest</a> • <a href="#dependency-graph">Deps / Impact</a> • <a href="#how-it-works">How it works</a> • <a href="#benchmarks">Benchmarks</a> </p>

</div>

`semble_rs` is a Rust port and superset of [MinishLab/semble](https://github.com/MinishLab/semble) built for AI coding agents. It returns the exact code chunks an agent needs, prints a token-cheap codebase tree instead of `ls -R`, and compresses 3 MB CI logs into 35 KB. One single binary, no daemon, no API keys, no GPU. Hybrid BM25 + [Model2Vec](https://github.com/MinishLab/model2vec) static embeddings with code-aware reranking, plus a dependency graph, AST chunking, and a `digest` pipeline for build / test / CI output.

## Quickstart

```bash
# Install Rust if needed, then:
git clone https://github.com/johunsang/semble_rs.git && cd semble_rs
cargo install --path .
```

The binary lands at `~/.cargo/bin/semble_rs`. On first run, the default embedding model `minishlab/potion-code-16M-v2` (\~32 MB) is downloaded from HuggingFace.

```bash
# Map the codebase (replaces ls -R)
semble_rs tree ./my-project --symbols

# Find code by what it does (replaces grep + cat)
semble_rs search "how is auth handled" ./my-project --outline

# Compress build / CI output before reading it
cargo build 2>&1 | semble_rs digest
gh run view <id> --log-failed | semble_rs digest
```

For agent integration (Claude Code, Codex, Cursor), see [Agent integration](#agent-integration).

## Main Features

- **Fast**: indexes the local repo (22 files) in \~150 ms, \~10 s on 1,600 files. Static embedder — no transformer forward pass at query time.
- **Token-efficient**: `tree` collapses `ls -R` by **4×–747×**; `--outline` is **-47%** vs full output; `digest` reaches **-98.9%** on real GitHub Actions logs.
- **Hybrid retrieval**: BM25 + Model2Vec embeddings are min-max fused, then reranked with definition, path, file-level evidence, and noise signals.
- **Self-reporting index**: every search states its freshness and any file it refused to read, `status --check-ready` turns that into an exit code for CI, and MCP accepts `refresh: true` after edits.
- **MCP + warm cache**: `semble_rs mcp` keeps indexes in memory across agent searches; repeated queries avoid model and repository reloads.
- **Local telemetry**: searches and optional 0-5 agent feedback are appended to `.semble/telemetry.jsonl`; nothing is uploaded.
- **Dependency graph**: `deps` / `impact` show what a file imports, defines, and what changes if you touch it. Optional Graphviz `--dot` output.
- **Build / CI compression**: `digest` auto-detects cargo, pnpm/npm/yarn/bun, tsc, pytest, go test, gradle, ruff, mypy, clang/gcc/cmake/make/swiftc, GitHub Actions.
- **Single binary**: no Python, no daemon, no API keys. Runs on CPU.

## Search

```bash
semble_rs search "auth flow" ./my-project --outline    # pass 1: structural overview
semble_rs search "loginWithEmail" ./my-project --compact   # pass 2: matching lines
semble_rs search "save model" https://github.com/MinishLab/model2vec   # git URL
```

`path` defaults to the current directory; git URLs are accepted (cloned shallow).

### Output modes

| Mode | Output | Token cost vs `--compact` | When to use |
| --- | --- | --- | --- |
| `--outline` | One signature line per chunk | **-47%** | First-pass structural scan |
| `--group` | Directory grouping + match lines capped at 3 (`+N` overflow) | \-47% | Many match lines per chunk |
| `--compact` | Score + path + every matching line | baseline | Precision scan |
| `--json --strip` | Chunk bodies (comments stripped) | +800% | Tooling / pipeline integration |
| `--json` | Chunk bodies (raw) | +900% | Tooling / pipeline integration |

**Recommended:** `--outline` to overview → `--compact` to narrow → `--json --strip` only if the chunk body itself is needed.

### Scoping and multi-query

Narrowing is query-time, so it never costs a rebuild — retry with a different scope instead of re-indexing:

```bash
semble_rs search "retry policy" . --glob 'src/**' --glob '!src/generated/**'   # ordered, last match wins, `!` excludes
semble_rs search "retry policy" . --lang rust,python                          # restrict to indexed languages
semble_rs search "save model" --also "ForbiddenError" --also "where credentials are validated" .   # three groups, one run
semble_rs search "save model" --also "ForbiddenError" . --fuse                # merge them by reciprocal rank
```

Glob rules follow `rg --glob`: a pattern without a slash matches the basename at any depth, and once any positive rule is given the default flips to "excluded". `--lang` excludes files the chunker gave no language to. Repeated queries share one warm index — the point is fewer tool calls, not just fewer keystrokes; without `--fuse` each group prints under a `--- group N ---` header (`--json` emits one JSON object per line instead).

### Coverage: ranked sample, not exhaustive

`search`, `find-related` and `navigate` return a **ranked sample**: top-k chunks, one representative chunk per file. That is what makes the output small enough to keep in a context window — and what makes it the wrong tool for an audit. A symbol used in 200 files returns `--top-k` files, never 200.

| You need | Route | Coverage |
| --- | --- | --- |
| What implements a concept, where a feature lives, cross-file context | `search` (BM25 + vector) | ranked sample |
| Symbol facts — who defines / references / calls it | `navigate` | ranked sample, exact whole-word matches |
| **Every** occurrence of a literal, config key or regex | native `rg` / `grep` | exhaustive |
| Files and line ranges, import graph, blast radius | `tree`, `deps`, `impact` | exhaustive over the index |

A ranked miss is not proof of absence, so every search states its own limits. Every search also states its **query coverage** — the IDF-weighted share of query terms the top results actually explain (`Coverage: 46% of the query terms are explained`); a low value with non-empty results tells the agent the window answers only part of the question. And when none of the query's tokens exists in the corpus vocabulary (BM25 zero-hit — the query names something this repository does not contain), the search emits a **weak-match note** telling the agent the sought functionality is probably not implemented here and may live in another repository. The default output carries an `index:` line, `--compact` / `--outline` / `--group` / `--json` send the same line to stderr to keep stdout byte-stable, and the MCP `search` response returns `freshness` (`fresh` / `possibly_stale` / `unverified`) plus a `skipped` object:

```text
index: possibly_stale; 2 file(s) over size cap not indexed (largest 2048 KB)
```

`possibly_stale` means a warm MCP entry was served inside the 2 s stamp-check window — pass `refresh: true` to force a re-check right after editing files. `unverified` marks a source the server cannot re-check (a git-URL clone stays as first fetched).

### `status` — what the index can see

```bash
semble_rs status .                    # one line per cached index
semble_rs status . --check-ready      # exit 1 unless an index exists with no drift
```

```text
root: /home/me/project
  model=minishlab/potion-code-16M-v2 scope=all files=1622 chunks=9841 dim=384 age=0d  skipped=2  ✓ fresh
  model=minishlab/potion-code-16M-v2 scope=code files=1490 chunks=9102 dim=384 age=1d  ⚠ stale: +3 ~1 -0 (run semble search to refresh)
```

`--check-ready` leaves the output untouched and only sets the exit code: *ready* means at least one cached index for that path exists and shows no drift against the tree. Use it as a CI gate, or as the single command to run before trusting a search miss. `skipped=N` is the coverage gap — files the walker admitted and the indexer refused for size (1 MiB for code and structured config, 8 MiB for Markdown, against a flat 1 MiB before).

### `find-related`

Given a `file:line` from a previous search result, returns chunks semantically similar to that location.

```bash
semble_rs find-related src/auth.rs 42 ./my-project
```

### `plan`

When the agent doesn't know where to start, `plan` runs a small search and prints a recommended sequence of `--outline` / `--group` / `--compact` / `deps` / `impact` commands.

```bash
semble_rs plan "fix auth flow bug" ./my-project -k 5
```

`plan` is a guardrail, not an oracle: low-confidence candidates are leads, not facts. Skip it when the symbol or feature name is already known.

### `--model`

All search-side commands accept `--model <hf-repo-or-local-path>` to override the default embedder. Also honours the `SEMBLE_MODEL_PATH` environment variable.

## Tree

`semble_rs tree` prints the codebase file tree using the same gitignore-aware index as `search`. It exists because `ls -R` on a real project explodes into tens or hundreds of thousands of tokens (`.git/`, `target/`, `node_modules/` all included). Measured on real repos:

| Project | `semble_rs tree` | `ls -R` | Reduction |
| --- | --- | --- | --- |
| this repo (Rust + `target/`) | **533 B** | 398,101 B | **747×** |
| 6,693-file Python backend | **3,950 B** | 254,066 B | **64×** |
| 325-file ML training repo | 838 B | 7,522 B | 9× |

```bash
semble_rs tree                              # current directory
semble_rs tree -d                           # directories only
semble_rs tree --max-depth 2                # cap depth
semble_rs tree --symbols                    # append top-level symbols per file
semble_rs tree --lang rust,python           # filter by language
```

## Digest

`semble_rs digest` collapses build / test / install / CI output. Errors, file:line:col, tracebacks, panic stacks, and failed-step bodies are always preserved — only progress lines collapse to counts.

```bash
cargo build 2>&1            | semble_rs digest
pnpm install 2>&1           | semble_rs digest
pytest 2>&1                 | semble_rs digest
gh run view <id> --log-failed | semble_rs digest
```

Measured on 15 real-world fixtures:

| Fixture | Raw → digest | Savings |
| --- | --- | --- |
| `cargo build` (clean, 218 crates) | 7,611 B → 59 B | **-99.2%** |
| `cargo test` (45 passing) | 3,368 B → 369 B | \-89.0% |
| `pnpm install` | 1,323 B → 349 B | \-73.6% |
| `tsc` (13 errors, 5 codes) | 1,085 B → 648 B | \-40.3% |
| `pytest` (4 failures) | 2,762 B → 2,330 B | \-15.6% |
| **GitHub Actions log (rust-lang/rust failed CI, real)** | **3.3 MB → 35 KB** | **-98.9%** ⭐ |
| `go test` (with panic + stack) | 1,034 B → 475 B | \-54.1% |
| `gradle test` (2 failures) | 1,232 B → 522 B | \-57.6% |
| `ruff` / `mypy` / `clang` / `cmake` / `swift` | varies | \-3% to -30% |
| **TOTAL (15 fixtures)** | **3.33 MB → 43 KB** | **-98.7%** |

Auto-detection covers cargo, pnpm/npm/yarn/bun, tsc, pytest, go test, gradle, ruff, mypy, clang/gcc/cmake/make/swiftc, GitHub Actions. Force a handler with `--format <name>`; inspect with `--show-format`.

## Dependency graph

```bash
semble_rs deps   src/auth.rs ./my-project                  # what this file imports / defines (flat)
semble_rs deps   src/auth.rs ./my-project --tree           # transitive imports as ASCII tree
semble_rs deps   src/auth.rs ./my-project --tree --max-depth 3
semble_rs deps   src/auth.rs ./my-project --dot | dot -Tpng > deps.png
semble_rs impact src/auth.rs ./my-project                  # who depends on this file (flat list)
semble_rs impact src/auth.rs ./my-project --tree           # reverse-dependency tree
semble_rs impact src/auth.rs ./my-project --dot | dot -Tpng > impact.png
semble_rs impact src/auth.rs ./my-project --cochange       # + git-history co-change partners
```

`--tree` (v0.9.1+) renders forward (`deps`) or reverse (`impact`) dependencies as an ASCII tree with cycle detection (repeated nodes marked `(cycle)`) and `--max-depth N` truncation (`…`). No external tool required, agent-readable.

`impact` is intended to be run before edits to a shared module to avoid surprises.

`--cochange` (opt-in) appends files with **no static import edge** that repeatedly changed in the same commits as the target — the blast-radius signal static analysis cannot see (pi-fovea-style heat memory: Jaccard + count scoring, 30-day half-life decay, bounded 400-commit window, cached by HEAD + tracked-file set). Static impact ordering is untouched; partners list below it with `[cochange=w]` weights. The MCP `impact` tool takes the same `cochange: true` parameter.

### `find-pattern`

Thin wrapper around `ast-grep` for structural queries that semantic search can't express:

```bash
semble_rs find-pattern 'fn $name($$$)' . --lang rust --compact
```

Requires `ast-grep` installed (`brew install ast-grep` or `cargo install ast-grep`).

## Encode

`semble_rs encode` exposes the embedding model as a CLI for scripting and debugging:

```bash
semble_rs encode "search result scoring"            # one vector → JSON array
echo -e "auth\nlogin\ntoken" | semble_rs encode     # stdin, one sentence per line
semble_rs encode "x" --model minishlab/potion-multilingual-128M
```

## Agent integration

Append a snippet like the following to your project-root `CLAUDE.md` or `AGENTS.md`. It works for Claude Code, Codex, Cursor (`.cursorrules`), Aider, and OpenHands.

`semble_rs` covers discovery; `rg` still owns exhaustive lookup. When a task needs *every* occurrence, a literal string, or a regex audit, native `rg` / `grep` is correct — the commands below return a ranked sample (see [Coverage](#coverage-ranked-sample-not-exhaustive)).

```markdown
## Code search and exploration

Use `semble_rs` instead of `ls -R`, and instead of `grep` + `cat` when you are looking for *what implements something*:

​```bash
semble_rs tree . --symbols                         # codebase map (cheap)
semble_rs search "<feature or symbol>" . --outline # pass 1
semble_rs search "<feature or symbol>" . --compact # pass 2
semble_rs deps   <file> .                          # what file imports / defines
semble_rs impact <file> .                          # files affected by changes
semble_rs status . --check-ready                   # index ready? non-zero exit = stale
# search / navigate return a ranked sample, not every match: for every
# occurrence of a literal, a config key, or a regex audit, use native rg
​```

Compress noisy command output before reading it:

​```bash
cargo build 2>&1 | semble_rs digest
pnpm install 2>&1 | semble_rs digest
gh run view <id> --log-failed | semble_rs digest
​```
```

`semble_rs savings` shows estimated tokens saved across past searches.

### MCP server

Run the stdio MCP server directly:

```bash
semble_rs mcp                      # index the process working directory
semble_rs mcp --path ./my-project  # default repo + background index prewarm
semble_rs mcp --include-text-files
semble_rs mcp --model /path/to/model
semble_rs mcp --rerank auto        # reranker policy: auto (default) | on | off
```

Use the following command/arguments in an MCP client configuration:

```json
{
  "mcpServers": {
    "semble_rs": {
      "command": "semble_rs",
      "args": ["mcp", "--path", "/abs/path/to/repo"]
    }
  }
}
```

The server speaks JSON-RPC over stdio, negotiates `2025-06-18` /
`2025-03-26` / `2024-11-05` protocol versions (newer clients get
`structuredContent` on every tool result), answers `ping`, and marks all
read-only tools with the `readOnlyHint` annotation.

**Tools (9):**

| Tool | What it gives the agent |
| --- | --- |
| `search` | Hybrid ranked search. Params: `top_k`, `content`, `globs`, `langs`, `queries` + `fuse`, `context_lines`, `line_budget` (results past the budget degrade to one-line `(elided N-M)` signature stubs — each stub costs 1 line, so the budget still bounds total output; the ranked map stays visible down to the last line), `output` (`full`/`compact`/`outline`), `rerank` (`auto`/`on`/`off`), `refresh`. Response carries `freshness`, `skipped`, and a `record_id` |
| `navigate` | Exact symbol facts (definition / references / callers / implementations / tests) over the syntax tree |
| `find_related` | Chunks semantically similar to a known `file_path` + `line` |
| `deps` / `impact` | File dependency + blast-radius facts, flat or as an ASCII tree (`tree: true`, `max_depth`) |
| `tree` | Token-cheap codebase map (the CLI `tree` command), replaces `ls -R` in sessions |
| `digest` | Compresses build / test / CI output text in-process (cargo, pytest, tsc, GitHub Actions, ...) — pass raw log output as `text`, get the digest back |
| `status` | Which indexes the server has resident for a repo: files/chunks/languages/freshness/skipped |
| `telemetry_feedback` | Rate a prior search via its `record_id` (0–5); stored locally |

Indexes are cached per `(repo, scope)` in the server process, with LRU
eviction (`SEMBLE_MCP_MAX_INDEXES`) and a throttled stamp check
(`SEMBLE_STAMP_WINDOW_MS`). With `--path`, the default repository is indexed
in a background thread at startup, so the first search lands warm.

**Reranker (opt-out):** `--rerank auto` (the default) reranks the top
candidates of non-CJK queries with the local
[`lightonai/LateOn-Code-edge`](https://huggingface.co/lightonai/LateOn-Code-edge)
cross-encoder (17M-param ColBERT-style model, Apache-2.0, downloaded as a
16 MB int8 ONNX on first use). Measured +8pt-class NDCG@10 on CosQA at
~80–110 ms per query; CJK queries skip reranking (the model has no CJK
training and measured negative there). `--rerank off` restores pure
first-stage ordering; `--rerank on` forces reranking even for CJK queries.
Set `SEMBLE_RERANK_MODEL=/dir` to point at a local copy of the model.

The default `potion-code-16M-v2` model is strongest on English identifiers and
comments. For repositories whose comments are Chinese or Korean, use
`minishlab/potion-multilingual-128M` (`--model` or `SEMBLE_MODEL_PATH`).
Measured on the [OCE-benchmark](https://github.com/oce-ai/oce-benchmark) suites
(Chinese-language queries, 100 each, Top-1 + nDCG@10 points out of 200) through
`scripts/eval/oce_bench_adapter.py`:

| Benchmark | code-16M-v2 | multilingual-128M | multilingual + rerank on |
| --- | ---: | ---: | ---: |
| Flask 3.1.3 (100 zh queries) | 55.0% | **64.2%** | 58.7% |
| cc-switch (100 zh queries) | 36.0% | **38.3%** | 34.6% |

The multilingual model also lifted Korean Recall@1 from 0% to 40% on the local
100-query set with no English regression. The LateOn reranker measures
neutral-to-negative on Chinese-language queries even when forced on (it is
code/English trained), which is exactly what the `auto` CJK gate guards: keep
`--rerank auto` (default) on mixed-language repos, reserve `on` for
English-only queries. Verified not-better alternatives (local distills aside,
none beat it on CJK terrain): `WiseIntelligence/static-bge-code-v1-st`,
`astanguyen/jina-code-static-256`, `futur/Qwen3-...-m2v` (broken artifact).
Agents should still keep exact repo vocabulary in queries.

### Local telemetry

CLI and MCP searches append JSONL records to `.semble/telemetry.jsonl`, including
the query, repository, result paths/line ranges/scores, result count, source, and
search latency. MCP search responses include a `record_id`; an agent can call
`telemetry_feedback` with that id, a 0-5 rating, and an optional note. This makes
the file directly usable as a local relevance dataset for later evaluation or
embedding-model fine-tuning.

Set `SEMBLE_TELEMETRY=off` to disable recording, or
`SEMBLE_TELEMETRY_PATH=/custom/path.jsonl` to move the file. Telemetry never
leaves the machine.

## How it works

`semble_rs` chunks every file with `tree-sitter` at function / class / module boundaries (line-based fallback for unsupported languages), then scores every query with two complementary retrievers: static [Model2Vec](https://github.com/MinishLab/model2vec) embeddings (default `minishlab/potion-code-16M-v2`) for semantic similarity, and BM25 for lexical matches on identifiers and API names. Both score lists are min-max normalized before weighted fusion.

After fusion, results are reranked with code-aware signals:

<details> <summary><b>Ranking signals</b></summary>

- **Adaptive weighting.** Symbol-like queries (`Foo::bar`, `_private`, `getUserById`) get more lexical weight; natural-language queries stay balanced.
- **Definition boosts.** Chunks that define the queried symbol (a `class`, `def`, `func`, etc.) outrank chunks that merely reference it.
- **Identifier stems.** Query tokens are stemmed and matched against identifier stems. Querying `parse config` boosts chunks containing `parseConfig`, `ConfigParser`, or `config_parser`.
- **File-level evidence.** The best three chunks are aggregated with diminishing returns, then one representative chunk is returned per file.
- **Path agreement.** IDF-weighted filename and directory matches help distinguish files whose content uses the same generic framework vocabulary.
- **Version and API conventions.** In repositories with `v3`/`v4`-style directories, generic queries prefer the newest canonical `core` tree while explicit `classic`, `mini`, compatibility, or version terms are respected. Builder/wrapper queries give a small preference to public `api.ts`/`api.js` modules.
- **Sibling-chunk boost.** Chunks adjacent to a top hit get a small boost — definitions and their helpers usually cluster.
- **Dependency boost.** Chunks in files imported by a top hit get boosted so call-chain context surfaces.
- **Noise penalties.** Test files, `compat/` / `legacy/` shims, example code, and `.d.ts` declaration stubs are down-ranked so canonical implementations surface first.

</details>

The embedder is fully static (vocab embedding lookup → mean pool → SIF weighting → L2 normalize). All of this runs in milliseconds on CPU.

## Benchmarks

Retrieval quality and token footprint are below. Any **end-to-end agent run**
(A/B with the tool off/on) must follow
[`benchmarks/PROTOCOL.md`](benchmarks/PROTOCOL.md) — paired configuration,
four metrics, and the six pitfalls that make such numbers meaningless.

### Retrieval quality — 100-query benchmark (this repo)

100 hand-labelled queries across 5 categories: exact symbol names, natural-language feature descriptions, scenarios, acronyms, and Korean queries. Default model `minishlab/potion-code-16M-v2`.

| Metric | Score |
| --- | --- |
| Recall@1 | 70% |
| Recall@5 | 90% |
| Recall@10 | 95% |
| MRR | 0.78 |
| Median latency | 150 ms / query (cold) |

| Category | n | R@1 | R@5 | R@10 | MRR |
| --- | --- | --- | --- | --- | --- |
| exact_symbol | 30 | 93% | 100% | 100% | 0.96 |
| nl_feature | 40 | 75% | 98% | 100% | 0.83 |
| scenario | 10 | 70% | 100% | 100% | 0.77 |
| acronym | 10 | 50% | 70% | 70% | 0.56 |
| korean | 10 | 10% | 60% | 80% | 0.27 |

Query set: `docs/eval_set_100.json` · per-miss analysis: `docs/benchmark_100.md`.

### Indexing and query latency by repo size

Standalone CLI invocations rebuild the index. MCP sessions keep indexes in memory,
so repeated searches over the same repository skip indexing and model reload.

| Repo size (code files) | Indexing + first query |
| --- | --- |
| 22 (this repo) | **\~0.15 s** |
| 57–120 | \~0.3–0.7 s |
| 1,600 | \~10 s |

`digest` is independent of repo size: 3.3 MB CI log → 35 KB in **\~20 ms**.

### Performance regression benchmarks (criterion)

Three benchmark suites cover the build, warm-load, and query paths. They
are the regression gate for performance-sensitive changes (index/encoder/
bm25/search); criterion compares against the last saved baseline and flags
regressions. Numbers are machine-relative (use them to compare before/after
on your own machine, not as absolute claims):

```bash
cargo bench                                   # all three suites
cargo bench --bench bench_search              # one suite only
cargo bench -- search/topk_sweep              # one group only
```

| Suite | Covers |
| --- | --- |
| `bench_indexing` | cold `from_path` build, streaming BM25, tree-sitter chunking, batch embed |
| `bench_warm_load` | warm cache hit, incremental refresh (1/10/100 files), touch-noise absorption |
| `bench_search` | hybrid query latency, top-k 5→50 sweep, digest compression |

### Token efficiency vs native shell tools

Measured on real projects:

| Operation | `semble_rs` | Native | Reduction |
| --- | --- | --- | --- |
| **Codebase map** (this repo) | `tree` **533 B** | `ls -R` 398 KB | **747×** |
| **Codebase map** (6,693-file Python backend) | `tree` **3,950 B** | `ls -R` 254 KB | **64×** |
| **Codebase map** (325-file Python repo) | `tree` 838 B | `ls -R` 7,522 B | 9× |
| **Code chunk lookup** (`--outline` vs `--compact`) | \-47% | baseline | \-47% |
| **Build log** (`cargo build` clean) | `digest` 59 B | raw 7,611 B | **-99.2%** |
| **CI failure log** (real GitHub Actions, rust-lang/rust) | `digest` 35 KB | raw 3.3 MB | **-98.9%** ⭐ |
| **15-fixture aggregate** | `digest` 43 KB | raw 3.33 MB | **-98.7%** |

> Agents using `grep + cat + ls -R` spend most of their context window on irrelevant code and noise. `semble_rs` returns only what matters and compresses the rest.

## Supported languages

| Language | Search | AST chunking | Dependency graph |
| --- | --- | --- | --- |
| Rust | ✓ | ✓ | ✓ |
| Python | ✓ | ✓ | ✓ |
| JavaScript / TypeScript | ✓ | ✓ | ✓ |
| Go | ✓ | ✓ | ✓ |
| Java | ✓ | ✓ | ✓ |
| C / C++ | ✓ | ✓ | ✓ |
| Kotlin | ✓ | ✓ | ✓ |
| Ruby | ✓ | ✓ | ✓ |
| PHP | ✓ | ✓ | ✓ |
| Swift | ✓ | ✓ | ✓ |
| HTML / CSS / Vue / Svelte | ✓ | line-based | partial |
| Other | ✓ | line-based | — |

## License

MIT

## Acknowledgements

- [MinishLab/semble](https://github.com/MinishLab/semble) — original Python implementation by Stéphan Tulkens and Thomas van Dongen. `semble_rs` is a Rust port + superset of their work.
- [Model2Vec](https://github.com/MinishLab/model2vec) and [model2vec-rs](https://github.com/MinishLab/model2vec-rs) — static distillation framework powering the embedder.
- Embedding model: `minishlab/potion-code-16M-v2`.
