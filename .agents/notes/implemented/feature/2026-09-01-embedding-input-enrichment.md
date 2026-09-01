# Agent Note: 嵌入输入的嵌入内容增强（whitespace 压缩 + 结构身份 header）

Status: implemented

## Problem

本项目嵌入通路的输入是 chunk **原始内容**（`chunks[].content` 直接进
`encode_batch_refs`）。两个可分离的输入质量改进，均来自 ripvec 实践
的共识形态：

1. **空白压缩（minify）**：缩进与空行消耗静态模型的固定 token 窗口，
   却不携带语义信号。512-token 窗口里塞进缩进空白，挤掉有效 token。
2. **结构身份 header**：chunk 的语法身份（在哪个文件、声明了什么符号）
   在嵌入窗口里被函数体实现细节稀释。嵌入模型区分"处理 HTTP 的
   函数 vs 注释风格相似但无关的函数"时，缺一个显式结构通道。

## Decision

新增 `embedding_input(content, header) -> String`（encoder.rs）作为
嵌入输入的统一构造层：

- **minify_whitespace**：缩进 2 列压 1 空格（`leading.div_ceil(2)`）、
  行尾空白剥离、3+ 连续空行折叠为 1。只作用于嵌入输入，
  **不触碰 `Chunk::content`**（展示/`--outline`/`--compact`/`--json`/
  match_lines 全部保持原始文本）；
- **identity header**：`// {file_path} | defines: {首符号名}`（或仅
  `// {file_path}`），让模型看到 chunk 的结构角色。首版 header 只取
  chunk 首符号名（`symbols[0]`），不解析 impl/class 容器链——那需要
  保存 tree-sitter 父链信息，留作 v2；
- **两个独立开关**：`SEMBLE_EMBED_MINIFY` / `SEMBLE_EMBED_HEADER`
  （默认 on，可 off 回滚）；都 off 时输出 == 现状；
- **`embed_input_version()`**：fold 进 `cache_path` 键
  （`cache.rs`），语义变化 → 缓存键变 → 自动全量重建，杜绝
  incremental refresh 在同一索引里新旧输入格式混存；
- **CACHE_VERSION 12 → 13**，`CachedIndex.embed_input_ver` 字段
  （`serde(default)`）随 payload 持久化；
- 冷构建与增量刷新（`apply_incremental_refresh` 的 fresh-encode
  点）统一走 `embedding_input`，同一设置下逐字节一致。

## Alternatives considered

- **不做** — 嵌入窗口被缩进与实现细节稀释是静态嵌入固有弱点；
  ripvec 的 header 实践与上游 `prepareSemanticText` 方向一致。
- **header 直接写进 Chunk.content** — 污染展示/行号语义；独立输入层
  是唯一正确形态。
- **首版就做完整 scope-chain（impl > fn 嵌套）** — 需 chunking 时
  保存 tree-sitter 父链信息 + schema 变更；首符号名 + path 已提供
  主要身份信号，全链留 v2。
- **连 BM25 一起改（meta-header 重试）** — 项目已有 -0.7pt 否决
  证据，且 BM25 富化与上游一致，无信息增量。
- **只做 minify 不做 header** — 实测 minify 对 cosqa 零变化（query
  多为英文短句，无空白可压），全部收益来自 header；两者一起上
  才能最大化。

## Consequences

**质量归因（cosqa dev500，500 样本，权威）**：

| 配置 | ndcg10 | mrr | hit5 | hit10 |
|---|---|---|---|---|
| minify + header（默认） | **0.2361** | **0.1779** | 0.290 | **0.428** |
| minify-only | 0.2262 | 0.1686 | 0.294 | 0.414 |
| 全关（== baseline） | 0.2262 | 0.1686 | 0.294 | 0.414 |

- header 独立净收益：ndcg10 **+0.0099**、mrr **+0.0092**、hit10
  **+0.014**（跨 500 样本，非噪声）；
- minify 对 cosqa 零变化（英文短句无空白可压），对**缩进密集的
  长代码 chunk** 的理论收益体现在 token 窗口利用率上（未单独
  量化，但无损失）；
- regression121：hit1=0.9008 / hit5=1.0 与基线一致（质量门无回退）；
- 展示通路零变化（`Chunk::content` 未动，单测 + 手工验证）；
- cache 键控正确：全关（键 A）与默认（键 B）独立缓存，来回切换
  各自 warm 命中，不混存。

代价：全量重建一次（缓存键变）；`embedding_input` 对每个 chunk
多一遍 O(内容) minify（parse/encode 主导的冷构建上可忽略）。

## Testing

- 单测 3 个（encoder::tests）：minify 缩进/空行压缩、embedding_input
  前置 header + minify、no-header 原样保留。`cargo test --lib`
  169 全过（166 + 新增 3）。
- 质量门：regression121 全量 + cosqa dev500 三层归因（见上表）。
- cache 端点：`SEMBLE_RS_TIMING=1` 验证 全关/默认 两套键各自
  `disk_cache_hit=1`（冷→warm），跨设置不混存。
- 展示不变：`--outline`/`--json` 输出的 chunk 内容逐字节原始
  （单测 + 手工）。
