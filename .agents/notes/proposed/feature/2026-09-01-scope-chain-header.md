# Agent Note: 父作用域签名 header（嵌入输入增强 v2，穷人版 late chunking）

Status: proposed

## Problem

#4（embedding-input-enrichment）实测 header 净收益 cosqa ndcg10
+0.0099，验证了"结构身份信号"方向有效。但 v1 header 只有
`file_path | defines: 首符号名`——缺 chunk 的**层级归属**（在哪个
impl/class 里）。

2024-2026 检索研究的共识方向 **late chunking**（整文件编码 token
states 后按 chunk 边界池化）让每个 chunk 向量携带全文件上下文，
nDCG 一致优于 naive chunking。但 Model2Vec 是静态查表模型（无
attention 交互），**严格 late chunking 不可行**。

可行近似：tree-sitter 父链在 chunking 时**已经解析**（parse 一次
喂 chunker + graph），把父作用域链（`impl Server > fn handle`）注入
header，等价于把文件层级上下文"压扁"进每个 chunk 的输入——静态
模型能吃到的最大份额的 late-chunking 收益。

## Proposal

v1 header 升级为三段式（作用域链存在时）：

```text
// src/http/mod.rs | impl Server > fn handle | defines: handle_request
// src/types.rs | defines: Config                      （无作用域链）
// src/README.md                                       （无符号，docs）
```

### 1. 作用域链提取（chunking 时一次完成）

`chunking.rs::collect_definitions` 已遍历语法树；新增
`collect_scope_chain(node) -> Option<String>`：

- 沿 `node.parent()` 向上收集容器节点（`impl_item`/`trait_item`/
  `class_definition`/`class_declaration`/`namespace_definition` 等，
  与 graph.rs 的 `get_language` 容器集一致）；
- 每层取容器名（`name`/`type` 字段），`>` 连接，最近容器在前；
- **接入点**：`Chunk` 不加字段（避免 schema bump）——作用域链在
  `process_one_file` 构建 chunk 时**直接算进 header 并暂存**？

不行——header 在 encode 时才拼装（`embedding_header(chunk)`），
chunk 需要携带作用域信息。两个选择：

- **方案 A（采纳）**：`Chunk` 加 `#[serde(default)] pub scope: Option<String>`
  （String 而非 Vec，多数 chunk 无嵌套作用域，~10-40 bytes）。
  CACHE_VERSION 13→14（chunk 内容不变但 payload 结构变）。
- 方案 B（否决）：encode 时重新 parse——为 header 重付 tree-sitter
  全量解析，本末倒置。

### 2. header 拼装优先级

`scope` 存在 → `// {path} | {scope} | defines: {symbol}`；
无 scope 有 symbol → v1 双段式；全无 → 单段 path。

### 3. 验证设计

- cosqa dev500：v2 header vs v1 header vs 无 header 三档归因
  （v1 已证 +0.0099，v2 目标在此基础上再 +0.005 以上才保留）；
- regression121：不劣化（符号类 query 走 BM25 主导，预期零变化；
  semantic 类是收益假设区间）；
- 单测：scope 链提取（Rust impl 嵌套 / Python class / 无容器顶层函数）、
  header 拼装三档、serde 往返。

## Alternatives considered

- **严格 late chunking** — 需 long-context transformer（Jina v2 类），
  与静态查表模型根本不兼容；换模型是全局质量变量（regression121
  全量重验 + 模型体积/延迟变化），超出本 note 范围。
- **把作用域链注入 BM25**（sym:/call: 式 meta-header）— 项目已有
  -0.7pt 否决证据（无 query-side 对应的索引期扩展）；BM25 通路不动。
- **只对超过 N 行的 chunk 注入 scope** — 短 chunk 同样缺上下文；
  header 本身 ~40 字节，全量注入无体积压力。
- **方案 B：encode 时重 parse 提取作用域** — 重付全量解析，
  带宽/延迟浪费，否决。

## Acceptance criteria

- cosqa v2 vs v1 header：ndcg10 ≥ +0.005（低于此则 v1 已够，撤销）；
- regression121 hit1/hit5 不劣化；
- `SEMBLE_EMBED_HEADER=off` 时与现状逐位一致（parity）；
- 缓存键随 embed_input_version 变化自动重建（v2 换新键，旧 v1 条目
  由同 root 去重治理清走——与 cache-governance note 联动）；
- 单测：三语言作用域链 + header 三档 + serde 往返。

## Risks

- 作用域链 token 占用：链最深 ~3 层 × ~15 token = 45 token（窗口
  的 9%），换来结构身份；cosqa 归因守门；
- Python 装饰器/嵌套类的链语义与 Rust impl 不同：首版只收集
  class/function 容器，语义边缘（decorated）保守跳过；
- `scope` 字段让 payload 膨胀：Option<String> + serde(default)，
  无作用域 chunk 为 None（0 字节），有则为短串；
- 与 cache-governance 的时序：v2 换键后旧 v1 条目成"同 root 旧
  版本"，由 governance sweep 清理——两个 note 有明确的先后依赖。
