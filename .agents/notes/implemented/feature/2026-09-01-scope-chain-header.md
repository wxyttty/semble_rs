# Agent Note: 父作用域签名 header（嵌入输入增强 v2，穷人版 late chunking）

Status: implemented

## Problem

#4（embedding-input-enrichment）实测 header 净收益 cosqa ndcg10 +0.0099，
验证了"结构身份信号"方向有效。但 v1 header 只有 `file_path | defines:
首符号名`——缺 chunk 的**层级归属**（在哪个 impl/class 里）。

late chunking（2024-2026 检索研究的 chunk 质量共识方向：整文件编码
token states 后按 chunk 边界池化）对 Model2Vec 静态查表模型不可行
（无 attention 交互）。可行近似：tree-sitter 父链在 chunking 时已解析
（一次 parse 喂 chunker + graph），把作用域链注入 header，把文件层级
上下文"压扁"进每个 chunk 输入。

## Decision

- **`Chunk.scope: Option<String>`**（serde default，None 为顶层声明）：
  收集定义节点的祖先容器链（`impl Server > fn handle`，最近容器在前）；
- **`chunking.rs::collect_scope_chain`**：沿 parent 链收集容器节点
  （impl_item/trait_item/mod_item/class_definition/class_declaration/
  class_specifier/namespace_definition/class_body），取 name/type 字段，
  空名跳过；
- **顶层容器定义**（`impl Server` 整体为 chunk）：无祖先容器时用
  **定义自身名**（`Server`）——chunk 的 body 属于该结构单元，这正是
  chunking 合并后最常见的形态（首版实现漏掉此形态，单测抓出后修正）；
- **assemble_chunks**：按字节区间重叠归属，合并 chunk 继承第一个重叠
  定义的链；
- **header v2 三段式**：`// path | impl Server | defines: handle`；
  无 scope 有 symbol → v1 双段式；全无 → 单段 path。零成本降级；
- CACHE_VERSION 13→14（payload 结构变化）。

## Alternatives considered

- **严格 late chunking** — 需 long-context transformer，与静态查表
  模型根本不兼容；换模型是全局质量变量。
- **作用域链注入 BM25（meta-header）** — 已有 -0.7pt 否决证据；
  BM25 通路不动。
- **encode 时重 parse 提取作用域** — 重付全量解析，本末倒置。
- **Chunk 不加字段、encode 时重算** — 同上否决（方案 B）。

## Consequences

- **cosqa 无法区分 v1/v2（验证边界，诚实记录）**：cosqa 语料以顶层
  函数/独立片段为主，scope 覆盖率≈0，v1/v2 数据逐位相同
  （ndcg10 0.2361）。v2 的价值判断转由真实仓库的结构覆盖率支撑：
  rustdesk 抽样 19 chunk 中 11 个（58%）携带非空 scope（`Enigo`、
  `SciterHandler` 等 class/impl 容器）——**方法/impl 体 chunk 全部
  获得了 v1 没有的层级身份**。
- regression121 hit1=0.9008 / hit5=1.0 无回退；`SEMBLE_EMBED_HEADER=off`
  时与现状一致。
- 成本：payload 每 chunk +Option<String>（None 占 1 字节 discriminant，
  有值 ~10-40 bytes）；header 最多 ~45 token（窗口 9%），被 symbol/path
  段的既有预算部分抵消。
- 对 class/impl 组织的仓库（Java/Kotlin/Rust 工程）是净新增信号；
  对纯脚本/顶层函数仓库（cosqa 类）无变化——**收益天然集中在
  结构化仓库**，这与 agent 实际检索的代码仓库形态一致。

## Testing

- 单测 3 个（chunking::tests）：嵌套定义提取链（含顶层容器名回填）、
  顶层定义 scope=None、header 三段式渲染。`cargo test --lib` 187 全过
  （184 + 3；首版"顶层容器 scope=None"的设计错误被单测抓出后修正）。
- 真实仓库：rustdesk scope 覆盖率 58%（11/19 抽样）。
- 回归门：regression121 hit1=0.9008 / hit5=1.0。
- cosqa v1/v2 逐位相同（语料限制，见 Consequences）。
