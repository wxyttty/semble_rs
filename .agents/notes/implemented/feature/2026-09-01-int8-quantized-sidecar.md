# Agent Note: 嵌入 sidecar 的 int8 标量量化（磁盘 4×，查询无损）

Status: implemented

## Problem

嵌入 sidecar 以 f32le 存储（每 chunk 256×4 = 1KB）。本机实测：openclaw
（245777 chunks）的 embeddings sidecar **240MB**，单仓库缓存合计 452MB。
磁盘、page-cache 占用与冷启动 page-fault 都随 chunk 数线性增长。

**研究结论**（Qdrant / Elasticsearch BBQ / sentence-transformers 三方
一致）：int8 标量量化对静态嵌入召回损失在百分点以下；静态嵌入（potion）
数值分布温和，per-dim min/max 校准足够。

## Decision

**实现过程推翻了原 Proposal 的查询端设计**，最终形态如下：

- **写入端**（采纳原设计）：`save_embeddings_i8` 在 f32 sidecar 旁写
  `embeddings.i8`（每元素 1 字节，`v/scale` 截断到 i8）+
  `embeddings.i8scale`（per-dim f32 scale，列最大 |v|/127；零列 scale=1.0
  防除零）。f32 恒保留，为权威源——量化是增量不是替换。
- **读取端（关键改向）**：原计划"mmap i8 + 查询时逐元素反量化"，
  openclaw 实测**比 f32 BLAS 慢 3.5 倍**（22ms vs 6ms）——LLVM 无法把
  i8→f32 转换循环向量化到 BLAS 质量，即使加 rayon 分片也只到 21ms。
  最终采用 **dequantize-at-load**：加载时一次性把 i8 反量化到内存 f32
  （rayon 并行，一次 ~20-40ms），之后查询走**原封不动的 f32 BLAS 路径**。
  int8 的收益落在磁盘与 I/O 维度（4×），查询速度持平 BLAS。
- **开关与键控**：`SEMBLE_QUANT`（默认 on，`=off` 回滚）折入
  `embed_input_version()` 的第 3 位——量化会话有自己的缓存条目，
  开关切换不串缓存；`from_mmap_quantized_or_f32` 在 i8 缺失/损坏时
  自动退回 f32。
- 途中实现过 mmap-i8 store 变体 + 混合精度点积路径，被 dequantize
  方案取代后**全部删除**（YAGNI；`EmbeddingStore` 保持 Owned/Mapped
  两变体）。

## Alternatives considered

- **mmap i8 + 查询时反量化（原 Proposal）** — **实测否决**：标量
  byte-decode 循环无法被 LLVM 向量化到 BLAS 质量，245k 行上 22ms vs
  f32 的 6ms；加 rayon 分片仅到 21ms。教训：int8 的收益在 I/O 维度
  而非计算维度，除非引入专用 SIMD（i8 dot product instructions），
  否则 per-query decode 是净损失。
- **binary 量化（1bit + rescoring）** — 32× 存储但需要二级 rescoring
  管线；#3 rejected 的教训（多级管线难归因）叠加，风险不成比例。
- **PCA 256→128 降维** — 2× 收益小于 int8 的 4×，且需离线投影矩阵；
  可与 int8 叠加（未来 Phase 3），先做单变量。
- **直接替换 f32 不留并存** — 违反可回滚纪律。

## Consequences

- **磁盘 4×**：openclaw embeddings sidecar 240MB → 60MB（i8）+1KB
  scale；f32 并存期总占用 +60MB（240+60），**Phase 2（f32 退役）后
  净省 180MB/仓库**——本 note 只承诺并存验证期。
- **查询速度持平 BLAS**：cosqa 场景 q_semantic_scan 4-6ms（f32 对照
  6-7ms），无回归。
- **冷启动 I/O 减半**：page-cold 场景 f32 偶发 644ms page-fault 风暴
  （240MB mmap），i8 路径未复现（60MB 读入）；warm load 稳态 i8
  515-536ms vs f32 497-503ms（dequantize 一次性成本 +20-40ms）。
- **质量零损失（超预期）**：cosqa dev500 on/off **逐位一致**
  （ndcg10 0.2361 / mrr 0.1779 / hit5 0.29 / hit10 0.428）；
  regression121 hit1=0.9008 / hit5=1.0 与基线一致。per-dim scale 的
  舍入误差（±scale/2）在 500 样本上无一排序翻转。
- 默认 on。回滚：`SEMBLE_QUANT=off`（一行环境变量），f32 全程保留。

## Testing

- 单测：`i8_sidecar_round_trip_preserves_direction`（3×4 矩阵量化往返，
  行余弦 > 0.999，零行跳过）；cache 全量 183 过（181 + 1）。
- 质量门：cosqa dev500 on/off 逐位一致；regression121 基线一致。
- 性能（openclaw 245k chunks）：稳态 q_semantic_scan 4-6ms（持平 f32
  BLAS）；page-cold I/O 优势明确（f32 偶发 644ms 风暴，i8 无）。
- 磁盘：i8 sidecar 60MB 确认（240MB 的 1/4）；`embed_input_version`
  第 3 位保证 on/off 独立缓存条目。
