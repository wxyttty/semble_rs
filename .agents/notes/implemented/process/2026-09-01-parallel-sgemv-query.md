# Agent Note: 查询期并行 SGEMV（mmap 矩阵的语义扫描多线程化）

Status: implemented

## Problem

`SemanticIndex::query` 的无 selector 路径用 `embeddings.dot(&query_norm)`
计算全库余弦相似度——ndarray 的 level-2 GEMV 在 macOS Accelerate 后端
是**单线程**的。对 mmap 承载的大矩阵（openclaw 241k chunk，~247MB sidecar），
单核内存带宽 ~50-80GB/s 意味着单次查询的理论下限就是几毫秒。外部证据：
ripvec 的 `parallel_sgemv` 源码注释记录了 macOS Accelerate 的 `cblas_sgemv`
单线程（仅 level-3 GEMM 多线程），M2 Max 上 1M×256 矩阵单次 sgemv
实测 ~76ms；按行分片 + rayon 后带宽扩展到 ~250GB/s，下限降到 ~4ms。

## Decision

新增 `encoder.rs::parallel_sgemv(matrix: &ArrayView2, vector: &ArrayView1) -> Array1`，
作为 `SemanticIndex::query` 无 selector 分支的 GEMV 实现：

- **分片规则**：`rows.div_ceil(threads)` 连续行段，每线程一个
  `matrix.slice(s![start..end, ..]).dot(vector)`（`rayon::par_chunks_mut`）；
- **SERIAL_THRESHOLD = 4096 行**：低于则单线程 `dot`（调度开销 > 带宽收益），
  高于则分片并行。理论依据：256 维 × 4096 行 = 4MB，低于 L2/L3 有效容量；
- **零语义变化**：每行的内积独立计算，无跨行浮点重结合——输出与单线程
  `dot` **逐位一致**（不是容差一致）。`select_nth` / sort 的 idx 决胜
  （perf-p0 确定性修复）不受影响；
- **mmap 交互**：`EmbeddingStore::Mapped` 的 `view()` 是惰性分页只读视图，
  并行分片让各线程读各自地址段，OS 预读器按线程独立推进，首次冷查询的
  page-fault 也并行化；
- **开关**：`SEMBLE_SGEMV=serial` 强制串行（回滚 A/B 用），默认并行。

## Alternatives considered

- **升级 ndarray 到多线程 BLAS 后端**（openblas-static）— 引入大型 C
  依赖、编译时间暴涨、跨平台矩阵行为漂移；rayon 分片零新依赖。
- **转 GEMM 批查询**（多 query 打包 level-3）— 本项目查询是单发
  （MCP 一次一个 query），无批可用；`bench` 子命令有批场景但非主路径。
- **half/int8 量化矩阵** — 改变数值语义（与零语义变化纪律冲突），
  且 mmap sidecar 格式变更，属另一个量级方案。
- **不修** — openclaw 规模的 semantic_scan 是查询段最大单块，每次查询
  都付；~40 行换带宽线性扩展，性价比明确。

## Consequences

- **收益（openclaw 实测，245k chunks）**：warm 查询 `q_semantic_scan`
  并行默认 **7ms** vs 串行 **17ms**，**2.4× 加速**（首次含冷 page-fault
  15ms，稳态 7ms）。openclaw 是 16k 文件 / 245777 chunks 的 TypeScript
  仓库，嵌入矩阵 ~251MB，正是 sgemv 单线程带宽瓶颈的典型规模——
  验证了 ripvec 的结论（单核 sgemv 带宽受限，按行分片用 rayon 恢复
  扩展）。
- **零语义变化（核心验收）**：`SEMBLE_SGEMV=serial` vs 默认并行在
  **同一构建、同一 cache** 下，openclaw 4 查询 + axum 24 查询
  `--compact` 输出逐字节一致（diff 空）——证明并行化不改变任何
  排序/路径/行号/分数语义。
- **规模边界**：小仓库（rustdesk 15094 chunks，`+0ms`）并行与串行
  几乎无差（15MB 未到带宽瓶颈，且回退阈值 4096 下多数小库走串行）；
  收益随矩阵增大而显著，openclaw 量级才体现。
- **代价**：无（零依赖，~40 行）；小矩阵自动回退串行，不劣化任何规模。

## Testing

- 单测 3 个（`encoder::sgemv_tests`）：10000×64 矩阵并行 vs 串行
  `dot` **逐位一致**；100×16 小矩阵回退串行仍精确；selector 路径
  （逐行循环）不受影响。`cargo test --lib` 169 全过。
- 回归门：regression121 hit1=0.9008 / hit5=1.0（与基线一致，mrr/ndcg5
  微升为源码演进噪声）。
- A/B 零语义变化：`SEMBLE_SGEMV=serial` vs 默认，axum 6 查询 ×
  `--compact -k 10`，排序+路径 **0 差异**（同一构建同一 cache）。
- 性能：rustdesk 15094 chunks 上 `q_semantic_scan=+0ms`（亚毫秒），
  未能复现 ripvec 超大矩阵收益（本机无此规模），仅确认回退阈值与
  分片逻辑正确。
