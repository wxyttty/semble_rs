# Agent Note: find_related 锚点解析增强（可操作失败提示 + 最近声明回退）

Status: implemented

## Problem

`find_related` 的解析失败提示只有一句 `"no chunk found at file and line"`，
agent 拿不到任何纠错信息，只能盲猜行号重试。两个缺口：

1. **失败提示无行动信息**：文件里有已索引 chunk 但行号落在缝隙里或超
   范围时，agent 不知道哪些行号有效；
2. **无最近 chunk 回退**：行号差一行/十行就整体失败。agent 从 search
   结果抄行号时经常差一点（`file:line` 引用行在 chunk 边界外一格）。

此外本项目 chunker 的 `///` doc-comment 大段与符号声明分离成不同
chunk——agent 锚在 doc-comment 行时，最相关的其实是**下一个声明
chunk**，而朴素"最近距离"回退会把 doc-comment chunk 自己返回。

## Decision

在 `utils.rs` 新增三函数，聚焦 find_related 锚点解析（`resolve_chunk` 原语义保留不动）：

1. **`resolve_chunk_detailed(chunks, file_path, line) -> Option<ChunkResolution>`**：
   - 精确命中（`resolve_chunk` 逻辑），`exact = start <= line && line < end`；
   - 若精确命中的 chunk 是 doc-comment 壳（trivial），也不返回，继续
     fallback（锚在 doc 行应落到声明）；
   - fallback：扫同文件 chunk，跳过 trivial doc 壳，取行距最近者；
     平局时声明 chunk（`symbols` 非空）胜出，声明间再平局取后者；
   - 文件无非 trivial chunk → None；
2. **`is_trivial_doc_chunk(chunk)`**：chunk 无 `symbols` 且每非空行都是
   注释行（`///`/`//!`/`//`/`/*`/`*`/`#`/`--`）→ 视为 doc 壳；
3. **`file_chunk_ranges(chunks, file_path)`**：同文件 chunk 的
   `(start, end)` 列表，供失败提示用。

接入两处：
- **MCP `find_related`**：解析失败时返回可操作错误（文件无索引 → 提示
  `try search instead`；有索引 → 列出 `Indexed line ranges: 10-38, 40-67`）；
- **CLI `find-related`**：同样提示 + 非精确命中时 header 标注
  `(No exact chunk at line N; using nearest chunk: path:s-e)`。

## Alternatives considered

- **只加失败提示，不做回退** — 提示解决"不知道哪里有效"，回退解决
  "知道有效区间还得再猜一次"；一起做才把重试次数压到 0。
- **回退到最近 chunk 不跳注释** — 实现更简单，但 doc-comment 锚点
  （agent 从 search 结果的 symbol 行附近抄行号的高频形态）返回注释块
  本身，语义错误；example 实测值得照抄"跳过 doc 壳"。
- **把行区间清单塞进 search 结果** — search 响应已够大，且只有
  find_related 失败时才需要；按需生成零成本。
- **fuzzy 全文件扫描（不限同文件）** — 行号锚点必有文件语境，跨文件
  回退只会制造惊吓。

## Consequences

- 收益：find_related 失败从"盲目重试"降到"读提示直接纠正"（可操作
  错误信息）+ 行号差一点不再整体失败（nearest 回退 + header 标注）。
  对 MCP agent 尤其有用——一次往返即可自纠，而非反复试。
- 边界：`resolve_chunk` 原函数保持 `line <= end_line`（含端点）语义
  不动，与 `resolve_chunk_detailed` 的 `line < end`（严格内部）分开——
  detailed 的 exact 更严格，边界行走 fallback，符合"差一行也该回退"。
- 代价：零（不触碰检索排序路径）；trivial 判定是 ASCII 注释前缀
  启发式，对 `#` 配置块（Python 全注释文件）保守，靠"同文件全 trivial
  时返回 None"兜底。

## Testing

- 单测 6 个（utils::tests）：精确命中、缝隙回退最近、doc 壳跳过、
  平局声明胜出、全 trivial 返回 None、file_chunk_ranges 排序。
  `cargo test --lib` 178 全过（172 + 新增 6）。
- 端到端（openclaw）：精确命中 line 52 正常返回；line 999（file 尾外）
  回退最近 chunk 且 header 标注 `(No exact chunk ... using nearest)`；
  不存在文件 → `No indexed chunks found ... try search instead`。
- 回归门：regression121 hit1=0.9008 / hit5=1.0（与基线一致）。
