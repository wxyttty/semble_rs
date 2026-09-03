# 2026-09-01 Qwen3-0.6B llama.cpp 本地嵌入实测（决策依据：是否替换默认 potion）

> **2026-09-01 质量对决补充（cosqa dev500 纯嵌入，同评分器）**：
> | 后端 | R@1 | R@5 | R@10 | MRR | 索引吞吐 | 峰值内存 |
> |---|---|---|---|---|---|---|
> | potion-code-16M-v2 | 6.8% | 29.0% | 42.2% | 0.176 | 43586/s (0.5s/20.8k) | ~300MB |
> | Qwen3-0.6B f16 llama.cpp | **11.2%** | 32.6% | **47.4%** | 0.223 | 28.7/s (728s/20.8k) | **1.85GB** |
>
> 英文标准集上 Qwen 仅小胜（R@1 +65%相对 / R@10 +5.2pt / MRR +27%相对），非碾压。中韩语预期大胜（历史 teacher 探针：Qwen zh MRR 0.827 vs potion 英文专用结构性短板），但被禁的基准未验证。内存问题已修：n_ubatch 8192→1024、n_ctx 1536、4 seqs/batch（compute buffer ∝ ubatch 是主犯，4.8GB→~600MB；KV per-seq 流需 n_ctx/n_seq_max > 最长序列）。f16 + 小批量 = 1.85GB 实测。20604 片段索引 12.1 分钟（jcfx 量级数分钟）。判决：**纯英文场景不值得换（+5pt R@10）；中韩语场景成立（用户自评查询延迟 27ms 可接受 + 预索引可接受）**。用户已禁止 archify 仓库评测。

## 2026-09-01 补充：vs zvec-grep (zg 0.2.0) 实测对比

SWE-QA-Bench 20 任务（zg 官方基准子集），纯检索层 A/B：gold = reference_answer 标识符 grep 验证定位的文件集（archify 同法，20/20 强标注）；同题同 pinned commit 仓库；zg 用 local/potion-code-16m-v2（与 semble 同款嵌入）。

- **semble R@5 80% / R@10 85% / MRR 0.657 vs zg R@5 60% / R@10 65% / MRR 0.543**（semble +20pt R@10，胜 9 任务 / 负 2 / 平 9；双 miss astropy:38、django:32）
- 延迟：zg 0.8s vs semble 3.1s（含首查建索引；zg 有常驻 server）
- caveat：20 任务小样本；gold 文件级标注利好文件聚合强的工具（semble 重排含文件聚合）；zg 发布的 Judge 指标是 agent 端到端未复现
- 结论：**zvec 引擎不引入**（C++ 依赖链 + 能力重叠 + 规模未到）；zg 值得抄的四点：
  1. `matchedBy=fts+vector` 命中通道透明标注（调试融合/agent 判断证据强度）
  2. hit 附符号摘要（`symbol: class BaseState`）——semble 有 tree-sitter，低成本
  3. `zg status` 索引健康度（Coverage/Truncated/Queue failed）
  4. A/B bench 工程化（pin commit + references 隔离 + 逐任务 trial）

## 2026-09-01 补充：zg 四优点吸收落地

用户拍板“开始吸收”，全部四条已落地（198 tests pass，无回归）：

1. **通道标注**：`SearchResult.channels: Option<String>`（types.rs），search_hybrid 从主通道 map 成员资格算 `fts` / `vector` / `fts+vector`（multiquery/focused-view 加分不虚报）；find_related 标 `vector`，search_bm25 标 `fts`；serde skip_serializing_if 使单通道路径输出不变。
2. **符号摘要**：print_json_stripped 透传 `symbols`/`symbol_lines`/`scope`（丢繁重的 calls/bases）；format_results 头行加 `[matchedBy=...]` + `  symbol: <scope链><前两个符号名>`。实测：`reflex/state.py:2170 [matchedBy=fts+vector] symbol: BaseState > __aenter__`。无语法树（js 模板）正确降级为空。
3. **`semble status <path> [--json]`**：index_status() 枚举缓存 meta 找同 root 条目，source_stamp 现树对比 diff_file_stamps，输出 files/chunks/dim/age + `+added ~modified -removed` stale 三态（metadata 级，无内容重验证）。实测：新建文件 +1、追加行 ~1、还原后 ✓ fresh；JSON 模式给 agent。
4. **A/B bench 协议**：方法论已入笔记，无代码。

附注：cache_dir/meta_path 从私有提升为 pub(crate)；plan.rs 四处测试构造补 channels: None。

## 结论（原速测部分）

**本地 llama.cpp 跑 Qwen3-Embedding-0.6B 与默认 potion 的索引吞吐差 ~2500-3700×，远超用户 100× 验收线；API 方案（batch64/2s≈32 texts/s）也只比本地快 2.8×，同样远超线。默认模型不换。若要 Qwen 质量只宜用于查询端/精排端（27ms/query 可接受），索引首步必须留在静态模型。**

## 实测数据（M4 base / 16GB / Metal，598 chunks = semble_rs/src 全量 750 字符窗口，110k doc tokens，长度排序分桶 16 seq × ≤8192 tok）

| 配置 | 索引吞吐 | 查询延迟(批量) | 模型加载 | 备注 |
|---|---|---|---|---|
| potion-code-16M-v2（encode_bench） | **38829-42846 texts/s**（25.8µs/text, avg 524 chars ≈ 5.2M tok/s） | embed <1ms | ~0.1s | 40k/s 远超此前 2-8k/s 的估算 |
| Qwen3-Embedding-0.6B **f16** llama.cpp | **11.4 texts/s**（2107 tok/s） | 27ms/query | 0.14s | f16 比 q8_0 快 10%——prefill 计算主导，量化无收益 |
| Qwen3-Embedding-0.6B q8_0 llama.cpp | 10.4 texts/s（1925 tok/s） | 26ms/query | 0.13s | 609MB |
| （历史）mlx-embeddings fp16 | 8.8 texts/s | ~22ms | 5.8s | Python 调度开销大、加载慢 45× |

- 按文本差 ~3400-3750×；按 token 差 ~2500×（potion 524 chars≈130 tok 归一）。此前 200-300× 估算错在 potion 吞吐拍脑袋（实际 26µs/text）。
- 1925-2107 tok/s ≈ M4 GPU fp16 GEMM 可持续峰值的 ~85-95%，**llama.cpp 路径已近硬件天花板，运行时优化空间 <20%**。
- llama.cpp 关键坑：官方 GGUF 的 seq-pooling 在部分 batch 形状下 embd_seq 为空（需 last-token output row 回退）；kv_unified=false 时 per-seq 流 n_ctx/n_seq_max 分割，批量 seq 数受限；`clear_kv_cache` 每批必调（复用 seq_id 会撞位置连续性检查）。
- llama-cpp-2 0.1.156 可用：`with_embeddings(true)` + `with_pooling_type(Last)` + `add_sequence(logits_all=false)` + `embeddings_seq_ith`；metal feature 编译即用。

## 质量冒烟（6 query，cosine top-3，query 带 instruction 前缀）

4/6 命中预期文件+内容。2 个 MISS：其一标注可疑（mcp.rs 667 行 vs main.rs 1200 行，查询词过泛）；其二 chunk_source 在 chunking.rs:734 属真 miss（"overlapping windows" 措辞与实际分块策略不符的可能）。样本过小，不构成质量结论——但吞吐差距已足以否决替换。

## 对后续方向的含义

1. 索引侧嵌入永远留在静态模型（40k/s）；重排此前已证伪，嵌入替换实测否决——**potion 默认配置第三次被确认为正确形态**。
2. 用户 API 备选（2s/batch64）仅 32 texts/s：相对本地 11.4/s 只有 2.8× 收益，相对 potion 仍是 ~1250× 差距——若 100× 是线，API 同样不过线，不必再评估。
3. 若确实需要 Qwen 质量且接受 27ms：唯一可行形态是**查询端编码或 top-k 精排**（首步 potion 召回 + Qwen 重打分），索引侧无 Qwen 参与空间。

## 产物

- bench：`~/code/codesearch/qwen3-llamacpp-bench/`（独立 crate，不入 semble_rs git；模型 GGUF 1.7G 在该目录）
- 复现：`cd ~/code/codesearch/qwen3-llamacpp-bench && ./target/release/qwen3-llamacpp-bench Qwen3-Embedding-0.6B-f16.gguf`
- potion 基准：`cd ~/code/codesearch/semble_rs && cargo run --release --example encode_bench`
