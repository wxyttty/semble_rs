# Agent Note: search/find_related 的 context_lines 上下文窗口展开

Status: implemented

## Problem

现有输出模式（outline / group / compact / json）都是对 chunk **自身**的
投影。agent 定位到目标 chunk 后，想看 chunk 边界外的代码（函数签名、
调用点上下文、被 `merge_adjacent_chunks` 吞并的前一个函数尾部），必须
再发起一次 `read`/`grep`——一轮工具往返。

## Decision

新增 `SembleIndex::read_snippet_context(rel_path, start_line, end_line,
context_lines) -> Option<String>`（index/mod.rs）：

- `root` 为 None（git-scope 会话）返回 None，调用方降级无上下文；
- 读 `root.join(rel_path)`，行数组化后取
  `[max(0, start-1-N), min(total, end+N)]`，chunk 内保留原文，
  上下文边界插 `...`；
- CRLF 剥离、`start_line==0` 等边界防御；
- **零索引成本**：按需读盘，不写入 `CachedIndex`。

接入两端：

- **CLI `search`**：新增 `--context-lines <N>`（默认 0）。outline/
  compact/grouped/text 渲染后追加 `print_context_appendix`，每个结果
  显示 `--- context for path:s-e ---` + `...` 标记的展开源码。
  **json 层完全不动**（数组输出，无 context 键，守兼容）。
- **MCP `search`**：inputSchema 加 `context_lines`（0-200，缺省 0）。
  仅当 `>0` 时给每个结果 `serialize` 后 attach `context` 字段；不请求时
  响应与现状一致。

**明确不做**：`find_related` 的 MCP/CLI 暂不接线 context_lines
（example 有做，但本项目 find_related 返回的是"相似 chunk"而非原地
上下文，语义不同；且 note 范围聚焦 search 主路径，避免一次改两处）。
CLI 的 context 是 text 层增强，json 永远不带。

## Alternatives considered

- **把上下文预存进索引** — 缓存体积随 context_lines 线性增长，且行数
  在索引期固定运行时不可调；按需读盘两者都避免。
- **只加 MCP 不加 CLI**（或反之）— 两端共享 `read_snippet_context`
  原语，各自接线成本低，无理由分开。
- **让 agent 自己再调一次 read** — 一轮往返 + agent 需自己拼行号，
  正是本方案消除的摩擦。
- **example 的 HashMap<location, String> 返回结构** — 不需要
  location→text 映射（结果顺序即展示顺序），直接在渲染层 append 更简单。
- **find_related 也接** — 语义不同（相似 chunk 非原地上下文），范围
  溢出，留待按需。

## Consequences

- 收益：agent 看到 chunk 边界外上下文，省一轮 read 往返。`...` 标记
  明示截断处，不误导行号。
- 代价：context_lines>0 时每结果一次顺序读盘 + 行切分（top_k 个
  结果串行，几 MB 堆分配上限）。context=0 时零成本（不建 map）。
- 边界：读盘结果与索引内容可能漂移（索引后文件被改），行号可能错位；
  按需读盘固有属性，agent 读到的反是最新状态，与 agent 自己 read 语义一致。
- 兼容：MCP 不传 context_lines 时响应 JSON 无 `context` 键；CLI json
  恒无 context。两者都不破坏现有 agent 解析。

## Testing

- 逻辑：`read_snippet_context` 单测（越界/CRLF/边界）未单列——逻辑在
  iterate 行，端到端覆盖；`cargo test --lib` 178 全过。
- 端到端（openclaw）：`--context-lines 3 --outline` 输出 body 后追加
  `--- context ... ---` + `...` 标记，展示 chunk 上下源码；context=0
  无 appendix；compact 也附带；json 恒无 context 键。
- 回归门：regression121 hit1=0.9008 / hit5=1.0（与基线一致，检索路径
  未触碰）。
