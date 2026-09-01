# Agent Note: PageRank 拓扑加权作为 rerank 信号（图中心度乘性 boost）

Status: rejected — Phase 0 离线重排显示乘性 boost 在本项目检索结果上零净收益（窄化 scope 下 import 图稀疏，且 boost 与原始排序相同），不满足"有正收益"验收

## Problem

结构重要性信号缺失：向量与词法对"描述详尽的测试文件"与"被全库依赖的
核心架构代码"一视同仁。本项目已有 `DependencyGraph`（文件级 import 边，
graph.rs），但目前只服务显式查询（deps/impact/navigate），没有
"文件在依赖网络中的位置"信号进入 ranking。外部证据 ripvec 用
import/call 图上的 PageRank 做乘性 boost，其 README 声称对
architecture 查询有收益。

## Proposal

**Phase 0 先行、纯离线验证、不改引擎**：
- 算全库文件级 PageRank，dump `file -> percentile` 表；
- 在 regression121 上离线重排已检索的 top-10 结果，对每个 file
  施加 `score *= sigmoid(percentile)` 乘性 boost，重新排序；
- 对比 hit1/hit5/mrr/ndcg5；净收益为负或噪声级 → 终止。

已实现 Phase 0 工具 `examples/pagerank_phase0.rs`（后随 rejected 删除）：
`SembleIndex::from_path`（复用 cache）→ 遍历 `graph.files` 的
`depends_on`（文件级 import 边）→ file-level PageRank（damping 0.85，
ε 1e-6，100 轮）→ 经验 CDF percentile → dump JSON。

## Alternatives considered

### Why not def 级调用图（ripvec 完整形态）？
需要 8 级调用解析级联 + MRO + Python alias，ripvec 单这块 7000+ 行；
本项目无此基础设施，先验证文件级信号的收益上限决定是否值得投入。
Phase 0 结论是文件级都无效，def 级投入无从谈起。

### Why not 加性 boost（normalized + alpha * pagerank）？
ripvec 自己保留乘性 sigmoid（新 ranking 层）与加性（旧 embed.rs）
两套，乘性对原始分布破坏小。Phase 0 用的是乘性，
已是最优形态仍无效。

### Why not alpha 自适应（density 公式）？
density 低了 alpha 就小，boost 更温和。Phase 0 扫描 alpha
0.3/0.5/0.8 全无影响，说明不是 alpha 大小问题，是信号本身在
本项目的检索 scope 下不可用。

## Acceptance criteria（未达成）

原计划：总体 ndcg5 不低于基线，且 architecture/semantic 类任一 +1pt
以上 → 进入 Phase 1。实际：

- **alpha 0.0 vs 0.3 vs 0.5** 三项指标（hit1/hit5/mrr/ndcg5）
  在 61 个"图非平凡"的任务上**逐位完全相同**——乘性 boost 对
  排序零影响，既无收益也无伤害；
- **全 0 图仓库（requests/axios/zod）：nonzero pct = 0%**，
  boost 完全失效。

## Consequences

- **根因（结构性，非调参）**：reg121 的检索 scope 是**窄化到子目录**
  （`requests/src/requests`、`axum/axum/src`、`zod/packages/zod/src`）。
  agent 通常搜 `src/` 子目录，而 import 图的边**跨出这个 scope 就被
  `resolve_dependencies` 丢了**——requests/axios/zod 的窄化目录内
  文件几乎无相互 import 边，图全稀疏，PageRank 分位数全 0。
  这不是本项目图构建的缺陷，而是"**检索 scope 窄于图边 scope**"
  的固有错配，PageRank 在此类场景天然失效。
- **即使图非平凡（axum/gin/commons-lang）**，top-10 结果的
  `file_path` 大多 pct=0.0（文件无 import 依赖，PageRank=0），
  或 boost 后排序与原始 score 排序恰好相同 → 无净变化。
- **教训**：PageRank 类"结构中心度"信号的有效前提是**检索 scope
  与图边 scope 一致**。本项目 MCP/CLI 默认搜子目录（agent 用法），
  与全库 import 图天然错配。若要重试，必须先让图覆盖检索 scope
  的**祖先目录**（如从 `src/` 向上到 repo 根建图），或把检索默认
  放宽到全库——两者都改变现有行为，投入产出不成比例。
- Phase 0 工具（pagerank_phase0.rs）已删除，无残留。note 留作
  "测过的败例"，防止"结构中心度信号"假设在未来同类工具上重犯。

## Testing（Phase 0 实测数据）

- `examples/pagerank_phase0.rs` 对各 repo 生成的 pct 表：
  全部 6 仓库 99-534 文件（用各自完整根时），但用 reg121 窄化
  root 时 requests=18/axios=63/zod=277 文件且 nonzero 均为 0%。
- 离线重排（--compact 提取 score + percentile 乘性 boost）：
  alpha 0.0/0.3/0.5 在 61 个图非平凡任务上 hit1=0.7971 /
  hit5=0.9565 / mrr=0.8686 / ndcg5=0.8901 逐位相同（boost 无影响）。
- 关键诊断：`pct non-zero frac` = requests 0% / axios 0% / zod 0% /
  gin 8% / commons-lang 26% / axum 98%。
