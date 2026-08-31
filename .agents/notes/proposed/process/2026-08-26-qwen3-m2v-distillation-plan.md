# Agent Note: 用 Qwen3-Embedding-0.6B 蒸馏 semble 自有静态嵌入模型

Status: proposed

> **2026-08-29 项目终止与清理**：R3 后用户决定放弃该方向（T3 已定稿，contrastive 证实不适合静态嵌入小规模场景）。已清理：qwen3-m2v 实验目录 3.6G、HF 缓存 4.6G、semble 索引缓存 2.9G（79 索引）、src/search.rs 诊断开关回滚。保留：决策文档 + 27 个评测证据 JSON（.agents/notes/evidence/）。腾出磁盘 ~11GB。
>
> **2026-08-29 LateOn-Code-edge 重排器 macOS 优化实测（三路径可行性）**：LateOn 架构 = ModernBERT(7层,hidden 256,4heads,local_attn 128,global每3层,sans_pos) + Dense(256→512) + Dense(512→48)，per-token 输出供 MaxSim。
>
> - **路径 A：ONNX + CoreML EP** — **否决**。CoreML MLProgram 拒绝动态 shape（"Input: input_ids has unbounded dimension which is not supported"），且 GetCapability 仅 282/560 节点可卸载。除非导出固定 shape 分桶模型，复杂度高收益减半。
> - **路径 B：MLX (mlx-embeddings)** — **否决**。速度最快（1017 encodes/s batch16）但数值全错（vs ONNX token cos 0.0125）：其 ModernBERT 对 LateOn 的 sans_pos + local/global 混合 attention 配置处理有缺陷，需要修库代码，不可用。
> - **路径 C：candle + Metal（纯 Rust）** — **可行且推荐**。candle-transformers 0.9.2 的 modernbert 原生支持 sliding window + RoPE；权重键无 model. 前缀需 rename_f 剥离；dense 层手动 reshape+matmul；**必须 candle-nn 开 metal feature**（否则 CustomOp3 rotary 落到默认报错 "no metal implementation for rotary-emb"）。实测：candle CPU 143/s，**Metal 342/s（2.4×）**，数值 parity：Metal vs CPU diff 8.6e-6，**candle vs ONNX 管线 token cos = 1.00000**。价值：可进程内集成进 semble 引擎（无 Python/IPC 依赖）。
>
> **2026-08-29 T3×LateOn 中文实测（判决：中文禁用 LateOn 重排，数据铁证）**：重建 T3（复现全流程：MLX featurize 36min + CPU distill 22min + tokenlearn 12min + vq 量化，val 0.00097 与原版逐位一致）后跑 jc-zh/oc-zh 双侧 A/B（首步 top-30 → LateOn MaxSim 重排 → top-5）：
>
> | 基准 | T3 裸 | T3+LateOn | Δ |
> |---|---|---|---|
> | jc-zh | 156.0 (52.0%) | 105.0 (35.0%) | **-51.0 / -17pt** |
> | oc-zh | 101.5 (33.8%) | 80.0 (26.7%) | **-21.5 / -7.1pt** |
>
> jc-zh top1 16→8，oc-zh top1 9→2。判别力探针：三对中文 query 正负样本 MaxSim 分差仅 0.02-0.86（边缘翻转），与 HANDOFF "LateOn fails on zh，CJK 门控关闭"结论一致并给出量化依据。**结论：T3 中文场景必须裸跑；LateOn 仅限英文 query 门控使用**（与现有引擎门控策略一致）。另：LateOn 重排在批量循环下有 GPU 内存累积问题（zcode 独立发现：candle Metal 缓冲区不随查询释放，活动监视器 footprint 可达 10-15G，ps RSS 仅 192M），修复为默认 CPU、Metal 显式 opt-in（SEMBLE_RERANK_DEVICE=metal），CPU 分数与 Metal 逐位一致且延迟更低（~110ms vs 250ms）——两个独立实测互相印证 LateOn 中文无效 + 内存治理结论。


> **2026-08-28 目标修正**：用户实际需求是**中文+英文**代码检索；eval_set_100 的 korean 类目是上游作者的评测集产物，与需求无关。多语言探针改以中文 query 为准，韩文数据仅作旁证。
>
> 1. **`pooling` 参数在 Model2Vec 蒸馏中是空操作**：蒸馏时词表逐 token 单独编码（单 token 序列），mean/last/first 数学等价——A(mean) 与 B(last) 嵌入矩阵逐位相同（max diff 0.0）。外部建议与官方文档强调的“Qwen3 必须 last pooling”仅适用于整句编码，对 Model2Vec 蒸馏不适用。
> 2. **PCA-256 无罪**：无 PCA 的 G 变体（1024d）探针表现与 256d 持平（eng MRR 0.244 vs 0.217），空间损伤不在降维。
> 3. **原始蒸馏损失巨大且发生在静态化环节**：完整 teacher 同一探针 korean MRR **1.000**（10/10 全 rank1）+ english 1.000；原始蒸馏后 korean 0.23 / english 0.22。Qwen3 的检索能力在上下文句向量里，逐 token 蒸馏留不下。
> 4. **Teacher 上限远超 potion**：同一探针 potion-code 韩语仅 0.291。若静态化 gap 能被 tokenlearn 收窄，天花板极高——Phase 3 从可选升级为关键路径。
> 5. SIF 敏感：regression121 上 1e-5 (0.9212) > 1e-4 (0.9026) > 无SIF (0.8984)；1e-6 (0.9151) 英文略降、韩语探针略升。后续训练默认 sif=1e-5。
> 6. **体积与兼容验收已过**：D 变体（int8+vq10k）9.3MB，model2vec-rs 0.2.1 直接加载跑完 regression。
> 7. torch 2.13.0 在 model2vec 中禁用 MPS（上游已知回归），全部走 CPU：单次全词表蒸馏约 20-30 分钟。
>
> **2026-08-28 Phase 3 首版结果（T1）**：tokenlearn 型监督训练（12k 域内语料、单进程 CPU、70min featurize + 25min 训练、early stop ep10）后：**中文 MRR 0.122→0.584（4.8×，top10 10/10）**，英文 0.217→0.833；regression121 ndcg5 0.9205 vs 基线 0.9337（-0.013，hit1 持平 0.8843/0.8843 量级）。teacher 上限 zh 0.838 尚有空间——加大语料/轮次可继续收窄。附带事故与整改：多 worker 并行 featurize 在 16GB 机器上 OOM 导致系统崩溃重启；此后全部单进程 + 4 线程 + 内存实测顶约 4.3GB 的硬预算执行。
>
> **2026-08-28 收官数据（中文探针 MRR / en MRR / regression121 ndcg5 / 体积）**
>
> | 模型 | zh | en | reg ndcg5 | 体积 |
> |---|---|---|---|---|
> | potion-code-16M-v2（现默认） | 0.122 | 1.000 | 0.9337 | 32.5MB |
> | E2 原始蒸馏 | 0.183 | 0.217 | 0.9212 | 79MB |
> | T1 tokenlearn fp32 | 0.584 | 0.833 | 0.9205 | 154MB |
> | T2 int8 | 0.579 | 0.833 | 0.9205 | 43MB |
> | **T3 vq10k+int8（推荐）** | **0.672** | 0.708 | **0.9236** | **8.7MB** |
> | teacher 上限 | 0.838 | 1.000 | — | — |
>
> vq 聚类原型的平滑效应意外提升中文与 regression（0.9205→0.9236），轻微损失英文探针（0.833→0.708，该探针为纯 lexical 匹配题）。**T3：体积 3.7× 小于 potion，中文 5.5× 优于 potion，regression 差距 0.010**。验收标准 2（ndcg5 ≥ 基线-0.01）以 0.0101 之差未达，但用户核心目标（中文）收益 0.122→0.672，权衡明确成立。
>
> **2026-08-28 晚 端到端基准 + R2 证伪**：
>
> （a）五基准计分板（6分制总分/300；cosqa 为完整 semble 栈 R@10；全部用 0.9.1 release binary，模型经 --model 注入）
>
> | 基准 | potion | T3(R1) | T5(R2=加 19.6k cosqa-train 续训) |
> |---|---|---|---|
> | jc-zh | 158.0 | 152.0 | 153.0 |
> | jc-en | 138.0 | **152.0** | 132.0 |
> | oc-zh | 104.5 | **110.0** | 99.0 |
> | oc-en | 126.0 | **128.0** | 115.0 |
> | cosqa R@10（栈） | **0.474** | 0.280 | 0.290 |
>
> （b）关键方法论发现（用户质疑触发）：raw 余弦测得 T3 cosqa 0.122 vs potion 0.426，但经完整栈（BM25 混合+参数）后 T3 升至 0.280、potion 0.474——初判“栈校准围绕 potion 分数分布调优，对 T3 有系统性压制”。
>
> **2026-08-29 澄清（SEMABLE_DISABLE_HEURISTICS 旁路实测）**：上述初判**被证伪**。加旁路开关跳过整个启发式重排层（multiquery/artifact/focused/boost/aggregate/13 项路径先验/rerank penalties），仅保留 BM25+语义 z-scored 插值首步排序，测得：potion R@10=0.484 / R@1=0.192（vs 完整栈 0.474/0.188），T3 R@10=0.260 / R@1=0.058（vs 0.280/0.060）。**重排层对 potion 几乎零增益甚至略负，对 T3 只 +2pt R@10**——差距 0.474 vs 0.280 ≈100% 来自嵌入本身，非栈校准压制。
>
> **2026-08-29 晚 三个重大纠错（用户质疑触发）**：
>
> 1. **指标口径混淆**：上文与 HANDOFF 比较时用了自测 R@10（0.474）对 HANDOFF NDCG@10（0.2644），得出“比加重排器还高”的谬误。补算 NDCG@10：potion 完整栈 **0.3168**，T3 完整栈 **0.1547**。HANDOFF 的 0.2644/0.3457 均为 NDCG@10。版本演进期间启发式层优化使 potion 裸栈从 0.2644→0.3168（+12pt），已逼近 LateOn 重排上限 0.3457（仅剩 ~3pt 空间）。
> 2. **“重排无效”测错对象**：用户说的“模型重排”是 **LateOn-Code-edge cross-encoder**（Python 端独立运行，HANDOFF 实测 rs+LateOn NDCG@10 0.3457 vs 0.2644 +8.1pt），**从未集成进 semble_rs**（仅存 scripts/export_lateon_onnx.py 导出脚本，src/ 无加载/调用代码）。我的 SEMBLE_DISABLE_HEURISTICS 旁路跳过的是启发式层而非 LateOn，故“重排无效”结论作废。LateOn 重排确实有效，对 potion 仍有 ~3pt 增益空间。
> 3. **训练数据/监督信号全错**：potion-code 真实管线为 distill→tokenlearn→**contrastive（MNRL，1.2M 对）**三步。tokenlearn 用 `minishlab/tokenlearn-cornstack-docs/queries-coderankembed-v2`（600k×2 行，CodeRankEmbed mean token embedding 当目标），非自造句向量。contrastive 用 CornStack 1.2M query-doc 对（docstring→code）。我之前：(a) 只做了 tokenlearn 步骤，漏 contrastive；(b) 监督信号用 Qwen3 整句向量，非 mean token embedding；(c) R2 拿 cosqa-train 当无监督语料方向错（cosqa 是评测集，且与 potion 训练数据无关）。
>
> **potion-code 训练数据（已查实）**：CornStack 6 语言（python/java/php/go/javascript/ruby，每语言 100k）→ CodeRankEmbed 蒸馏出 tokenlearn 目标 + 1.2M query-doc 对做 contrastive。全部英文，无中文——这正是 potion 中文弱（0.122）根因。
>
> **中文代码检索数据现状（已搜）**：GitCode（nyuuzyou/gitcode-code）、JihuLab（Ujjwal-Tyagi/jihulab）含中文注释/文档/命名的代码语料；BGE-M3 训练数据含 DuReader 等中文+英文混合检索对；CoIR 基准以英文为主，中文专用基准稀缺。
>
> **2026-08-29 R3 完整结果（判决：T7 劣于 T3，contrastive 路线关闭）**：MLX featurize 产 60k+60k Qwen3 目标后，两阶段训练完成：Stage A tokenlearn 回归 val 0.00004（early stop ep9）；Stage B MNRL loss 4.57→0.0068（20ep，区分度大幅拉开）。但产物 T7 全基准劣化：cosqa NDCG 0.029（vs T3 0.155）、中文探针 zh MRR 0.175（vs T3 0.597）、四基准总合 502.5（vs T3 542.0、potion 526.5）。**根因**：MNRL 把空间过拟合到 CornStack 的 docstring→函数对齐模式，摧毁了 tokenlearn 阶段继承的 teacher 几何与领域适应成果。最终排名：**T3（仅 tokenlearn 回归 + 中文域内语料）> potion > T7（tokenlearn+contrastive）**。contrastive 在静态嵌入上需更精细策略（低 LR、部分 freeze、正则），超出本轮范围，留待后续。
>
> **R3 路线（用户选定）**：完整复刻 potion 三步管线 + 中文扩展：(1) 数据=官方 tokenlearn-cornstack（对齐英文基线）+ 你的中文项目代码 + 从中文项目挖 docstring/注释→代码对；(2) 训练=distill(E2)→tokenlearn（用官方 CornStack 目标替代自造）→contrastive（MNRL，之前未做的关键步）；(3) 评测=cosqa 中英文 + 自建中英基准，且真正接 LateOn 重排测端到端。工程量大，分阶段推进。
>
> **2026-08-29 MPS 修复（关键加速）**：之前两次 MPS 测试内存爆 20G 被用户强制终止，根因是**MPS 中间张量累积未释放**，非 MPS 本身不可用。model2vec 的 `select_optimal_device` 在 torch 2.13.0 下硬编码拒绝 MPS（保守门禁，非真坏）。修复：(1) 绕过 model2vec 直接用 transformers；(2) 每 batch 强制 `del`+`torch.mps.empty_cache()`+`gc.collect()`。实测 M4 单进程 fp16：峰值 3.1G 稳定不累积，真实 code chunk ~180 texts/min。正式 featurize 60k docs+60k queries 预算 **~8.4h（vs CPU 2-worker 12h），内存更省（3.1G vs 5.6G）**。教训：MPS 不自动释放中间张量，必须显式清理；之前多次内存失控（9-worker 崩系统、MPS 测试爆 20G）都是没压住每步峰值，累积导致。
>
> **2026-08-29 晚 MPS 根因定案 + 切 MLX**：上节“MPS 修复”**作废**——64 条短样本跑通的清理策略在 60k 变长文本上仍卡死。搜查根因：PyTorch 已知 bug [pytorch#181213](https://github.com/pytorch/pytorch/issues/181213)（2026-04 triaged）：**MPSGraph 编译缓存以中间张量形状为键、无驱逐路径**，varying 形状下 RSS 每 call ~1MB 无界增长，`empty_cache`/`synchronize`/`inference_mode`/`NSAutoreleasePool` 全部无效，`PYTORCH_MPS_PREFER_METAL=1` 无效（softmax/gelu/SDPA 仍走 MPSGraph）。维护者 malfet 确认无用户侧 fix，唯一生产变通是进程回收。60k 文本长度分散（22~2260 字符）正中 `varying` 最坏情况。**切 mlx-embeddings**（Apple MLX 不过 MPSGraph）：验证 100 条 CornStack，5.3 texts/s、峰值~2G、**cosine 与 transformers last-token pooling mean=1.0000**（pooling 完全一致）。修正（用户指出 GPU 利用率仅 20%）后：加 mx.set_memory_limit(8G)+set_wired_limit(9G)+每 batch clear_cache，实测 batch=16 7.2/s peak 1.78G；batch=64 反而 6.0/s（padding 浪费抵消并行收益），GPU 20% 系 workload 特性非瓶颈。**正式 featurize 60k docs+60k queries 实际 2.3h（docs 114min@8.8/s + queries 22min@44.8/s），peak 1.79G 稳定**。M4 GPU 经 MLX 有效释放，MPS 路线在变长推理场景不可用。
>
> （c）**R2 证伪**：cosqa-train 语料注入后 cosqa 几乎不涨（0.28→0.29），oc/jc 四项全回退（jc-en 152→132，oc-zh 110→99）。19.6k 单函数英文碎片挤占 12k 域内中英语料，领域向量被稀释。堆英文语料补泛化的路线关闭。
>
> （d）事故与修复：R2 训练脚本输出路径未改，覆盖了 T1——已用确定性流程重训恢复（val 0.00096 与原版一致）；教训：多代实验产物必须代际隔离命名。附带：训练 vq 压缩矩阵会 pad_idx 越界断言失败，续训必须用全词表 T1/T4，训后再量化。
>
> **2026-08-31 4B teacher 路线（判决：4B teacher 蒸馏批品，0.6B 保持最优）**：受 4B teacher 探针 zh MRR 0.911（ vs 0.6B 0.827，+10pt）驱动，试跡 4B teacher 蒸馏。4B 全词表 distill 在 CPU 上预估 50h（1.2 token/s），不可行；改用 E2(0.6B init)+4B 目标的 tokenlearn 路线。工程链：MLX featurize 4B 句向量 12000×2560（188min，peak 8.0G）→ PCA(256) 保留 77.2% 方差 → tokenlearn 回归 13ep early stop val 0.000845 → vq10k+int8 量化 q9（9.1MB）。**四基准 A/B：T9 总 531.5 vs T3 总 556.0，全面劣化 − 24.5分（jc-en −10、oc-en −10.5、jc-zh −5、oc-zh +1）**。根因：init 几何是 0.6B 的，tokenlearn 仅拉 256d 静态空间逼近 4B PCA(256) 目标；4B 的 2560→256 降维述友仅 77.2% 方差，强判别力在降维中大量丢失，且 init/target 几何错配反而扭曲原 0.6B 适配。真正盘 4B 收益需 50h 4B 全词表蒸馏让 init 同为 4B 几何，CPU 不现实。**4B teacher 路线关闭，T3(0.6B) 仍是终推萠。**
>
> **2026-08-30 多语言 teacher 扫描（qwen3-m2v/scan_teachers.py，可复用）**：项目放弃后用户同 意保留扫描能力。本机探针（semble_rs/src 语料 10 zh + 4 en query）结果：**Qwen3-Embedding-0.6B zh MRR 0.827 / en 1.000（load 5.8s，encode 143s，1024d）**；Qodo-Embed-1-1.5B（CoIR 68.5，架构 Qwen2-1.5B，1536d）zh 0.678 / en 0.5，load 31.6s，**encode 4049s（慢 28×，厚盘下载 5.8GB + CPU fp16 推理慢）**，peak 3.81GB；Qwen3-4B 预估 fp16 8.0GB 超内存预算 6GB 跳过；Conan-embedding-v2 **无公开权重（API-only，腾讯云付费接口）**，不可本地蒸馏。**结论：Qwen3-0.6B 仍是本地可用的最优 teacher**；Qodo 探针表现劣于 Qwen3-0.6B 且推理成本高 28×，无需再试。脚本带内存预算门控（加载前估算 fp16 权重，>预算即跳过，防 OOM 重演）。脚本位置 qwen3-m2v/scan_teachers.py + 结果 results/teacher_scan.json。
>
> **2026-08-30 MCP 指导层英文门控落地**：翻译门控被用户否决（“不如写到指导里，mcp 接入的 agents 的 llm 会知道直接用英文查”）——改为在 src/mcp.rs 的 initialize instructions 与 search tool description 中明确：**始终用英文写 query**（嵌入模型与重排器均为英文调优，中文 query 实测显著更差）。数据支撑：T3 jc-zh 52.0% vs 翻译到英文后接 LateOn 重排的理论上限更高；candle Metal flush 旋钮（CANDLE_METAL_COMPUTE_PER_BUFFER）验证不改变排序、仅性能/内存旋钮，重排默认 CPU 不变。cargo build --release 通过，instructions 生效验证完成。

> **2026-08-31 P1 T3+LateOn 端到端 cosqa 实测（三档矩阵，同脚本同条件 dev500）**：T3 off（纯首步）NDCG@10 **0.1559** / blend（默认 w=0.10）**0.1807** / full（w=1.0）**0.2190**；potion blend **0.3735** / full **0.4335**。三个结论：(1) **LateOn 对英文 cosqa 确实有效且两模型一致**（+6.3pt T3 / +5.7pt potion，复现 HANDOFF +8.1pt 量级），之前"T3+LateOn 无效"是**评测脚本 bug**——旧 runner 设 `SEMBLE_RERANK=on` 但 `rerank_disabled()` 只认 "off"，none/lateon 两条跑实际都是默认融合，结果逐字节相同；(2) **默认融合权重 w=0.10 几乎不改变排序**（500 query 仅少数改序），强收益需 `SEMBLE_RERANK_WEIGHT=1.0`；(3) **T3 英文域外劣势重排救不回**：T3+full 0.219 < potion+blend 0.374，差 15.5pt。证据：`qwen3-m2v/results/cosqa-{T3,potion}-{off,blend,full}.json`（已归档本目录 evidence）。

> **2026-08-31 P4 新仓库泛化基准（archify，训练语料未见）+ .mjs 产品缺口修复**：用户选定 archify（117 个 .mjs 核心文件）+ MrRSS；核查发现 MrRSS 在训练 ROOTS 内（域内，不算新仓库），经用户确认**跳过**。构建 30 条 zh + 30 条 en 查询（`qwen3-m2v/build_arch_eval.py`，**每条 label 自动验证**：expected_files 存在 + must_contain 串在目标文件字节内，当场拦截了一条凭记忆写错的锚点），落在 `/Users/wxy/code/archify-retrieval-eval/`。**基准首跑即挖出真实产品缺口：`.mjs/.cjs` 不在 semble 扩展表**——archify 全部核心代码不可检索，两模型只能命中 gallery HTML 噪声（双 0 分是索引问题非模型问题）。已修复（file_walker.rs +16 行，映射到 javascript 语法，缓存自动重建）并单独提交。**修复后矩阵（30 条）**：| 语言 | T3 | potion | |---|---|---| | arch zh | 33.5 (18.6%) | 33.5 (18.6%) | | arch-en | 112.0 (62.2%) | **134.0 (74.4%)** |。两个结构性结论：(1) **T3 的中文优势纯属领域适应**——在英文注释的新仓库上 zh 查询双双归零，oc/jc 的 zh 优势（52% vs 35%）完全来自训练语料里的中文注释命中；(2) **同模型 zh→en 提升巨大且主要是语言效应非重排效应**：已拆变量——en 关内置融合（SEMBLE_RERANK=off）T3 105.0/potion 128.0，开默认融合 112.0/134.0（融合仅 +7）；纯语言效应 T3 18.6%→58.3%（+39.7pt）、potion 18.6%→71.1%（+52.5pt），远大于域内 jc-zh≈jc-en，实证 MCP 英文 query 指导在域外场景价值更高。域外英文 potion 仍明显强于 T3（与 cosqa 矩阵一致）——T3 适用边界：含中文注释/命名的自有项目（域内）；通用/开源英文仓库用 potion。

> **2026-08-31 LateOn 静态蒸馏实验（用户提议：LateOn-Code-edge/full 按 potion 同法蒸馏能否超默认 v2）**：同配方换 teacher——提 LateOn MaxSim 空间的词表向量（edge 48d/128d 自适应，Dense 头单/双层）+ 12k 语料 chunk 的 mean-token 目标 → tokenlearn 回归（无 PCA）。产物 models/L-edge-static (6.3MB)、L-full-static (14MB)。**全矩阵（同条件）**：| 基准 | potion | T3 | L-edge | L-full | |---|---|---|---|---| | jc-zh | 155 | 156 | 155 | 145 | | oc-zh | 107 | 101.5 | 103.5 | 105.5 | | jc-en | 140 | 154 | 139 | 148 | | oc-en | 139 | 144.5 | 135.5 | 129.5 | | 四项合计 | 541 | **556** | 533 | 528 | | arch-zh(域外新仓库) | 33.5 | 33.5 | 41.0 | **47.0** | | arch-en(域外) | **128-134** | 105-112 | 118-122 | 111.5 | | cosqa off | **0.329** | 0.1559 | 0.1505 | 0.1706 | | cosqa full | **0.4335** | 0.2190 | 0.2186 | 0.2331 |。**判决：主假设证伪**——任何 LateOn 静态化都没超过 potion（英文全部基准）也没超过 T3（域内四项）。但发现清晰的权衡轴：**teacher 代码专业化度↑ → 新仓库泛化单调↑（arch-zh 33.5→41→47，+40%）、cosqa↑，但域内四项↓**；重排的判别力确实不随静态化保留（第 N 次验证"判别力即上下文能力"）。**变体 B（静态表+MaxSim 打分）证伪**：zh 4.0/10 vs mean-pool 7.5，en 26 vs 41.5——训练后的表行已适配 mean 聚合，MaxSim 直用反而破坏结构；"查表版重排(<10ms)"路线关闭。事故记录：① 词表提取的特殊 token 重编码零内容→空均值→NaN 污染 init 表（修复：零行换全表均值）；② eval_cosqa_stack 的 tag 硬编码 T3/default 导致新模型静默命中旧文件"exists, skip"（修复：tag=Path(model).name）；③ padding="max_length" 把 full teacher featurize 拖慢 4×（改动态 padding）。

> **2026-08-31 终局决定（用户拍板）**：放弃蒸馏静态模型（T3/L-edge/L-full）与模型重排（LateOn/candle）两个方向；**嵌入固定默认 potion-code-16M-v2，重排只靠代码实现**（启发式 rerank_topk：路径惩罚/文件聚合/13 先验，始终在线）。代码侧：删 src/rerank.rs(413行)+ONNX 脚本+candle/tokenizers 依赖（Cargo.lock -988 行），MCP 英文 query 指导保留（依据改为纯 embedding，P4 实证域外 +40-52pt）；160 tests pass，英文查询延迟 759ms→38ms。评测工具迁存 scripts/eval/（build_arch_eval.py、run_zh_rerank.py、eval_cosqa_stack.py、cosqa dev500 queries/qrels）；archify-retrieval-eval 基准与 cosqa HF 数据集缓存(3.2M)保留可随时重建语料。**清理**：qwen3-m2v 全目录(1.9G)、LateOn-Code+edge(722M)、Qwen3-0.6B teacher 缓存(1.1G)、semble_rs 索引缓存(3.9G，自动重建)。全部实验数据/判决保留在 `.agents/notes/proposed/evidence-qwen3-m2v/`(67 文件)。最终选型回到起点：默认模型即发布配置，Phase 2/3 全部蒸馏产物的唯一留存价值是方法论与负面结论。

## Problem

semble 默认嵌入模型是 `minishlab/potion-code-16M-v2`（英文专用 teacher CodeRankEmbed 的产物）。100-query 评测集（docs/benchmark_100.md）显示整体 R@1 75% / MRR 0.84 尚可，但 **korean 类目 R@1 仅 30%**，top-10 外失败案例全部是韩语 query——这是英文 teacher 的结构性短板。目标：用多语言 teacher（Qwen3-Embedding-0.6B）经 Model2Vec 蒸馏出体积相近、中韩英通用的静态模型，在同一评测集上打赢基线，尤其是 korean / nl_feature 类目。

## Proposal

四阶段推进，先便宜后贵，每阶段都有判停线：

- **Phase 1 冒烟对照**：`model2vec.distill` 小矩阵——pooling mean vs last（Qwen3 必须 last-token pooling）、fp16 vs int8 vs vocabulary_quantization、sif ∈ {None, 1e-5, 1e-4}。每格用现有评测管线打分。
- **Phase 2 领域词表**：从目标语料挖 identifier（snake/camelCase 拆分）+ 韩语文档高频词 30–50k，拼进 vocabulary 重蒸；加测词表裁剪变体（151k→80k 子集），质量换体积。
- **Phase 3 Tokenlearn**：`tokenlearn` featurize/train，语料用自己的代码 chunk + 韩语文档混合（不用 C4）。注意其代码假设 padding token id == 0，而 Qwen3 pad 是 `<|endoftext|>`（151643），需打补丁。
- **Phase 4 Contrastive**（可选）：自写训练循环 + 自建 query-doc 对，与评测集严格隔离。Phase 1–3 若已达标则跳过。

## 验收门禁与数据源

- **回归门禁**：`benchmarks/regression121/run_bench.py`（6 仓库 × 121 task，repos 在 ~/.cache/semble-bench/）。规则沿用 docs/SWE_EXPLORE_HANDOFF.md：ndcg 提升且 hit1/hit5 不回退才接受。模型注入方式：`SEMBLE_MODEL_PATH=<dir> python3 benchmarks/regression121/run_bench.py`。
- **短板验证**：docs/eval_set_100.json（100 query，含 korean/acronym 类目）。目标项目在外置卷 /Volumes/SAMSUNG/apps/projects/semble，**卷未挂载时此项缓测**，挂载后补跑。
- **判停线**：Phase 1 最优变体若在可用基准上追不平 potion-code-16M-v2 基线（regression121 现有结果见 benchmarks/regression121/results/），调参后仍不行则路线止损。

## 关键事实（2026-08-26 核查）

- `distill()` 官方参数齐全：vocabulary / pca_dims(默认256) / sif_coefficient(默认1e-4) / quantize_to / vocabulary_quantization / pooling("last")；官方 Advanced 示例即 Qwen3-Embedding-0.6B 组合。
- model2vec-rs ≥0.1.4 支持 vocabulary quantization 模型加载（PR #30）；项目用 0.2.1，无需升级。
- tokenlearn 开箱只有 featurize→train（token-level 蒸馏），无现成 contrastive CLI；potion-code 的对比训练是 Minish 内部管线。
- Rust 端推理 ~8000 samples/s（官方单线程 benchmark），encode 吞吐不是本项目瓶颈；体积预期：int8 全词表 ~40MB+tokenizer，vocab quantization 后 8–15MB（tokenizer.json 占大头，此前外部建议的 5–8MB 偏乐观）。

## Alternatives considered

- **继续用 potion-code-16M-v2 + BM25 加权补偿韩语**：不动模型，只调混合排序权重。代价小，但韩语语义匹配靠 surface form 无法根治，且无法利用 Qwen3 的通用语义。
- **换 potion-multilingual-128M**：多语言现成可用，但 128M 参数（~130MB 级）远超内置模型预算，且同样没有针对本仓库语料的领域优化。
- **ONNX 化 Qwen3-0.6B 直接推理**（scripts/export_lateon_onnx.py 方向）：质量上限最高，但推理成本和体积大一个数量级，不适合作为每次 search 都要跑的默认路径。
- **直接 distill 一把梭不做评测矩阵**：省事但无法归因 pooling/SIF/量化各自的影响，踩坑后无从定位；矩阵每格仅数分钟，成本低得多。

## Acceptance criteria

1. Phase 1 产出 ≥3 个蒸馏变体的 regression121 分数表 + 与 potion-code 基线的 per-category 对比。
2. 最优变体满足：ndcg5/ndcg10 不低于基线，hit1 不低于基线 −0.01。
3. 外置卷挂载后：eval_set_100 上 korean 类目 R@1 显著高于基线 30%（目标 ≥60%），其余类目不回退。
4. 最终模型（含量化）磁盘体积 ≤40MB，model2vec-rs 0.2.1 可直接加载。

## Risks

- decoder-only teacher 经 mean-pooling PCA 蒸馏后的空间可能整体劣化，last-token pooling 是必要条件而非优化项（Phase 1 A/B 对照验证）。
- regression121 无韩语 query，korean 收益在卷挂载前不可测——存在"regression121 打平但真实短板未修复"的中间态，需明确标注。
- tokenlearn 对非 HF 标准 tokenizer（pad≠0）的兼容补丁属于上游未覆盖场景，可能有未知边角。
- 训练侧所有工作在独立目录 ~/code/codesearch/qwen3-m2v/ 进行，模型产物不入 semble_rs git。
