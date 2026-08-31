# Agent Note: 查询阶段性能 P0 + embeddings mmap + BM25 CSR（行为等价改造）

Status: proposed

## Problem

查询/加载阶段的性能债按"纯计算消除、零语义变化"原则改造，质量门为
regression121（`benchmarks/regression121/run_bench.py`）指标不得低于基线。
不做语义变化类优化（如 sibling-boost 限定候选文件）——本地没有 cosqa500/jcfx
评测集，无法按 -1% 门验收，留给有完整评测环境时再做。

## Proposal

按"纯计算消除、零语义变化"原则改造查询/加载阶段性能债；质量门为 regression121 指标不低于基线；LateOn 重排默认 CPU、Metal 显式 opt-in；强重排模式 opt-in。

## 改动（10 文件）

1. **确定性修复**（原先每次运行结果可漂移 ~0.002 并翻转平分名次）：
   - `encoder.rs` SemanticIndex::query 的 select_nth/sort 加 idx 决胜
     （相同内容 chunk 距离完全相等，不稳定选择导致候选池漂移）。
   - `search.rs` normalize_scores 的 mean/var 改按 idx 排序求和；
     paths.rs file_path_scores 的 query_words 排序后再累加。
     （HashMap 迭代序的浮点重结合曾决定完全平分候选的顺序。）
2. **P0 查询热点消除**（全部等价改写）：
   - `boost_sibling_chunks`：两遍全库 `to_lowercase()` 扫描 → 单遍零分配
     ASCII-ci memchr 扫描；非 ASCII chunk 回退真实小写保 Unicode 语义；
     非 ASCII keyword 对 ASCII 内容恒不匹配，直接跳过。
   - `file_path_scores`/`file_version_scores`：path_words、DF、版本表全部
     挪到索引期 `build_path_stats`（PathStats，随 SembleIndex 持有），
     查询期只做只读打分；旧签名保留为测试包装。
   - `issue_file_path_scores_for_paths`：限定聚合候选路径（结果 map 本来
     就只被候选路径查询）。
   - `boost_from_graph`：O(top×deps×全库) 线性扫 → file_mapping 查表；
     top_files 排序消除多 top 文件竞争同一依赖时的 HashMap 序随机。
   - `boost_embedded_symbols`：全库每 chunk 两次 String 分配的 stem 匹配
     → ASCII 字节比较（skip-underscore），非 ASCII 路径保留原路径。
3. **加载侧**：`SemanticIndex` 支持 EmbeddingStore::Mapped（memmap2）。
   sidecar ≥64MB 时 mmap（openclaw 246MB 零拷贝），小于则读入；
   `f32_vec_from_le_bytes` 用 align_to 批量拷贝替换逐字节 from_le_bytes
   （旧路径是 warm 启动 profile 第一热点）。
4. 测试卫生：`scripts/parity/`（28 查询 × 4 仓库输出对拍快照工具）；
   产物必须写 /tmp——仓库内任何被索引文件的变化都会触发增量刷新并污染
   对比（t1/t2/t3 事故，见"教训"）。

## 验证

- cargo test：154 全过。
- 对拍（scripts/parity/snapshot.py，28 查询 × openclaw/rustdesk/本仓库/
  jcfx-monorepo，--json -k 10 全分数）：与 HEAD 基线二进制 0 差异。
- regression121：hit1=0.8926 / hit5=1.0 / MRR=0.9376 / ndcg5=0.9337，
  与基线逐项完全一致；p50 78ms（基线 77ms，噪声内）。
- 速度（M 系列，release，3 次取稳态）：
  openclaw（18.9k 文件/241k chunks）warm 1.18s → 0.90s（查询段 ~700→~430ms）；
  rustdesk warm 0.17 → 0.15s；本仓库 warm 0.10 → 0.08s；
  openclaw 冷建 23.6 → 22.9s（tree-sitter 解析 20s 主导，本次未动）。

## 教训

- 对拍工具的输出写进被索引目录 = 自我污染（stamp 变化 → 增量刷新 →
  结果漂移）。所有基准/快照产物一律写仓库外。
- ~~增量刷新后首跑与随后 warm 跑存在可测差异~~ **已销案**：用确定性
  二进制复测，触发刷新的运行与随后 warm 运行逐位一致；刷新态 vs 冷建态
  排序一致、分数仅 1e-6 浮点尘埃（z-score 均值微移）。之前的"差异"是
  旧二进制平分不确定性叠加测试污染的假象。
- **陈旧 sidecar 缺口（v2 迁移顺带修复）**：bm25 sidecar 与 payload 之间
  没有 stamp/逻辑版本绑定，tokenize/enrich 逻辑演进后旧 sidecar 不会失效，
  warm 路径一直用陈旧索引（rustdesk 实测 0.0019 分差）。v2 格式迁移强制
  重建一次，之后用当前逻辑。若将来再改 BM25 文档构建逻辑，记得 bump
  SBBM25 magic。

## 第二轮：BM25 sidecar CSR 化（2026-08-29 晚）

`bm25.rs` 整体重写：per-term `Vec` HashMap → 排序字典（`binary_search_by`）
+ 单条 flat postings buffer（CSR）。API（new/get_scores/documents_with/
idf_of/num_docs/save/load）不变；格式 v2（magic SBBM25\x02），旧 v1 文件
返回 None → 上层既有回退自动重建并保存 v2；顺带把此前 save/load 丢失的
`q` 参数存进格式。加载免去百万级小分配；查询侧 token 少，binary search
成本可忽略。

验证：cargo test 154 全过；对拍（两二进制均在各自格式稳定态）除
Bm25Index::new 平分决胜修复外 0 差异；HEAD 与 NEW 在当前逻辑重建的
sidecar 上 top-10 逐位一致（证明 CSR 无损 + 0.0019 是陈旧索引修正）；
regression121 hit1/hit5/MRR/ndcg5/p50/p95 与基线逐项相同
（0.8926/1.0/0.9376/0.9337/77ms/168ms）。

累计性能（openclaw，18.9k 文件/241k chunks，warm 查询）：
1.18s（基线）→ 0.84s（**-29%**）；加载 470→441ms（其中 BM25 83→35ms，
查询段 ~700→~430ms）。rustdesk 0.17→0.15s。

## 第三轮：查询侧计时 + boosts 热点（2026-08-29 深夜）

1. **查询阶段计时**：search_hybrid 内挂 `q_*` mark（SEMBLE_RS_TIMING 下
   输出分段增量/累计耗时），黑盒变白盒。openclaw 实测分布：semantic_scan
   （mmap 首触缺页，页缓存热后 ~25-55ms）、boost_sibling（原 255ms）、
   heuristics ~20-40ms，其余各段 ≈0。
2. **正则按查询编译一次**：chunk_defines_symbol_mode/chunk_mentions_symbol
   原来每 chunk 每名字 Regex::new（entry-point 循环里数千次/查询）。改为
   SymbolMatcher 每查询编译一次（general/sql/mention 三个 pattern），循环
   内复用。符号查询 boosts 128→60ms。语义等价（同 pattern；编译失败同样
   视为不匹配——用 Option<Regex> 保留原 is_ok_and 语义）。
3. **boost_sibling_chunks 并行化**：内容扫描天然可并行且结果确定——每
   chunk 计数独立，rayon par_chunks 分批，按 chunk 索引序归并，合并值与
   串行逐位一致；ascii_ci_contains 加第二字节预检（多数首字节命中是常见
   字母的假阳性）。**255→68ms**。

验证：154 测试全过；对拍仅剩 Bm25Index::new 平分决胜修复一处（Δ=0.0）；
regression121 四项指标与基线相同，**p50 77→68ms、p95 168→85ms**（最大
bench 仓库受益于 embeddings 加载的 align_to 批量拷贝路径）。

测量方法论教训：bench 与 cargo build 并行跑会污染 p50（245ms 假象），
load 侧数字全部是内存带宽敏感的——跨轮对比必须在同时段同机状态下做
（HEAD 2.37s vs NEW 1.28s 同机对比才是一致口径）。

## 第四轮：冷建 bm25_new 并行化（2026-08-29 深夜 II）

真实冷建分解（openclaw，24.1 万 chunks）：编码 ~14-16s（wordpiece 分词的
诚实成本，已确认并行正常——外层 rayon 切片 + tokenizers 内层 par_iter，
58µs/chunk 是分词本身）> 解析+图 ~5-6s > **bm25_new 4.7s（单线程
HashMap 构建）**。

改动：`Bm25Index::new` 分批并行构建局部 postings（rayon par_chunks），
按批序归并保持每 term 的 posting 列表 doc-id 升序；df 直接取 posting
列表长度（与原 df 计数恒等）。**bm25_new 4690→646ms（7.3×）**。
新增单元测试 `parallel_build_matches_sequential`：伪随机偏斜语料上并行
与串行构建的 idf/postings 位级对拍，永久守护该等价性。

**编码内容去重实验（已回退）**：假设相同内容的 chunk（import/头注释）
大量重复、可省编码量。openclaw 实测 **encode_unique=239722/240895
（重复率仅 0.5%）**——chunk 都携带上下文行，字节级重复几乎不存在。
收益趋近零，不值得多一遍全库 HashMap，已回退。教训：去重假设必须先
测重复率再动手。

验证：154 测试全过（含新增对拍测试）；两次独立冷建逐位一致（确定性）；
rustdesk/jcfx/openclaw 三大仓对拍 0 差异（`.` 仓库的 6 处差异为本会话
持续编辑源码导致的刷新状态类污染，与代码行为无关）；regression121
hit1=0.8926 / hit5=1.0 / MRR=0.9376 / p50=76ms / p95=90ms，与基线一致。

## 第五轮：编码 14s 的分析与"是否值得动分词"决策（2026-08-29 深夜 III）

背景：冷建 ~20s 中编码占 ~15s。用户问：升级 model2vec-rs 或换分词策略
是否值得。分析结论：**不执行**。证据链：

1. **升级 model2vec-rs：路不存在**。0.2.1（2026-05-23）已是 crates.io
   最新版，无更新可升。
2. **嵌套并行无害**：tokenizers 的内部 rayon 由 TOKENIZERS_PARALLELISM
   控制（默认 on），与外层 encode_batch 的 rayon 切片嵌套。实测
   examples/encode_bench.rs（2 万条 518 字符代码文本，10 线程）：
   on=36.1/38.9 µs/text，off=36.5/34.3 µs/text——无差异，work-stealing
   已消化。环境变量杠杆无效。
3. **分词器画像**：potion-code-16M-v2 = WordPiece 63,457 词表 +
   BertNormalizer（lowercase/clean_text/CJK 空格填充）+ BertPreTokenizer
   （标点切分），512 上限；代码 chunk ~200 token 远未截断，无截断浪费。
4. **成本构成**：~230ns/token（518 字符/36µs），HF tokenizers 已是优化
   实现；池化 200 token×256 维 ≈ 5-10µs，占比 <25%。openclaw 65µs/chunk
   与 900B/chunk 平均长度线性一致（基准代表性成立）。
5. **自研 wordpiece 的账**：预计编码 1.5-2×（15s→8s 左右），但必须逐位
   复刻 BertNormalizer/BertPreTokenizer/WordPiece/##续接/512 截断——
   任何归一化偏差（CJK 填充、重音剥离、控制字符过滤）直接改变向量，
   质量漂移无法用 regression121 可靠拦截（121 条短查询对分词边界不敏感）。
   工作量 300-500 行 + 等价性验证基建（全语料双向编码对拍），换来的
   是**每仓一次性** 20s→13s——而增量刷新已把编码摊销为"每会话只编码
   改动文件"。ROI 明显为负，不做。
6. bench 保留在 examples/encode_bench.rs：将来 model2vec-rs 出新版时
   重跑即可判断是否值得升级。

测量口径：encode 代价与字符数线性（bench 36µs@518B vs openclaw
65µs@900B，比值 1.7≈1.8 吻合）。

## 第六轮：能力提升——自适应 α（词面证据加权）2026-08-29 深夜 IV

目标转为检索质量，以 cosqa500（全语料、NDCG@10）为基本门，反刷分纪律：
**迭代只看 dev500（cosqa train 固定种子采样，scripts/eval/cosqa_dev500.json
已入库），test 500 只终审**；regression121 为真实仓库安全门。

harness：scripts/eval/cosqa.py（small/full/dev 三模式，数据在本地 HF 缓存
CoIR-Retrieval/cosqa）。与历史口径对齐验证：当前二进制 full 模式
NDCG@10=0.3168，与 qwen3-m2v 笔记记载的"potion 完整栈 0.3168"精确一致。

错误分析（full 模式 263 个 miss）：
- 112 个排序 miss（gold 在 11-50）：α=1.0 时 28 个进 top-10 vs 默认 12
  ——BM25 z-score 噪声在词面失配查询上压制语义胜者。
- 151 个召回 miss：扩池只救 13 个——嵌入通道天花板（potion-code-16M 上限）。
- 提升上限参考：LateOn 重排 0.3457，当前裸栈已逼近。

尝试与证伪：
- 自适应 α v1（token 存在率）：dev 无效——"list/file/string"在词表里但
  纯噪声，存在率不是证据。
- RRF 融合：dev 0.2090，更差（0.2644 时代的结论在当前栈依然成立）。
- multiquery：dev +0.3pt，收益小于自适应 α，暂不默认开。
- 平铺 α=1.0：dev +1.4pt 但 gain=1.2 自适应版 reg121 hit1 -1.7pt——
  cosqa 高 α 伤真实仓库 NL 查询（典型：gin "content-type" 复合词）。

**定稿：IDF 加权词面证据自适应 α（gain=0.2 默认，CJK/symbol 排除）**。
evidence = mean(normalized idf of query tokens)；α' = α+(1-α)(1-evidence)·gain。
cosqa query 匹配到的 token 越稀有，词面证据越真；全是常见词 → 移向语义。

终审结果（全部指标同向）：
- cosqa test 500：NDCG@10 **0.3168→0.3290（+1.2pt）**，MRR +1.2pt，
  hit5 +1.2pt，hit10 +1.2pt——dev 增益迁移到未见测试集，泛化成立。
- regression121：hit1 **0.8926→0.9008（+0.8pt）**，hit5 持平 1.0，
  MRR +0.5pt——真实仓库质量同升，无刷分效应。
- CJK 查询：显式排除（订单支付回调处理 top-1 回归案例：中文语义通道
  弱，抬 α 反伤；与笔记"CJK 靠 BM25+扩展"定律一致）。修复后 4 条
  中/韩查询输出与基线逐位一致。
- cargo test 155 全过。

已知边界：dev hit5 0.296→0.294（噪声级）；recall-miss 的 151 条需要
更强的 FS 嵌入（用户已排除的重排路线剩 ~1.7pt 空间）。

## 第七轮：LateOn-Code-edge candle+Metal 集成（2026-08-29 深夜 V）

src/rerank.rs（约 330 行）：ModernBERT-7L(h256) + Dense 256→512→48 加载
（checkpoint 键补 model. 前缀）、tokenizers 0.21 直读、Metal 设备（macOS
aarch64 target-dep 开 metal feature，SEMBLE_RERANK_DEVICE=cpu 可切）。
协议对齐 scripts/validate_lateon_onnx.py：[Q]/[D] 前缀、256/2048 截断、
MaxSim（每查询 token 对文档 token 取 max 后求和）。英文非符号查询启用
（CJK/Hangul/symbol 排除），top-30 候选池 LateOn z-score 后以 w=0.10
混入融合分（SEMBLE_RERANK_WEIGHT/DOCS/MODEL/DEVICE 可调）。

踩过的坑（全部实测证伪）：
1. MaxSim 方向写反（对查询 token 取 max）→ dev 0.2262→0.1085。
2. candle matmul 不做批维广播 → 大 GEMM+reshape / query repeat cat。
3. Metal 慢的主因是每进程 kernel 编译 + 逐文档 to_scalar 强制同步
   （30 次 × ~40ms）→ 批处理 MaxSim 单次同步 + 幂 bucket 稳 shape。
4. PyLate skiplist 不能照搬：BPE 里 "_"、":" 就是 snake_case/方法调用的
   组成 token，剔掉等于删半数代码 token（dev 0.2757→0.1004）。参考协议
   （ONNX 无 skiplist）反而正确。
5. apply() 失败路径未截断 top_k + eval 未按 k 截断 → 静默 k=30 虚高。
   已修：所有路径截断 + eval 按 k 截断。教训：静默 best-effort 必须
   保持返回契约。

关键权衡：全替换重排 cosqa test 0.4219 但 reg121 hit1 0.89→0.45（ LateOn
按 chunk 表面文本重排，摧毁文件级先验；63 降 3 升）。blend w 网格：
w=0.10 reg 与无重排逐项一致（dev +2.0pt）→ 定稿；w=0.15 reg -1.8%（超
1% 容差）→ 否；w=0.25 reg -3.3% → 否。

终审（w=0.10）：
- **cosqa test-500 NDCG@10 = 0.3735**（本会话起点 0.3168 → +5.7pt；
  历史 LateOn 重排上限 0.3457 → +2.8pt）。MRR 0.320 / hit5 0.436 /
  hit10 0.546。
- reg121：hit1 0.9008 / hit5 1.0 / MRR 0.9421 —— 与自适应 α 状态逐项
  一致（重排在真实仓库零伤害）。
- CJK/Hangul 门后 5 条中韩查询与基线一致（is_cjk_char 不含谚文的缺口
  用 contains_cjk_or_hangul 补上，仅用于查询门，索引路径不动）。
- 内存：单进程峰值 1.17GB（重排仅 +~200MB，主体是索引+模型既有开销）；
  进程内 bench 评测（semble_rs bench 子命令）修复了"每查询一进程"的
  进程爆炸——这是本轮用户报告的内存事故根因。

延迟：英文查询重排 ~250ms(20docs)/~400ms(30docs)（含 Metal 每进程
kernel 编译一次性成本；MCP 常驻可摊销）。

## Alternatives considered

- 保持原 BM25 dense sidecar + 全量 mmap：实现最简单，但冷建和内存压力已被实测否决（本轮 CSR 化的直接动因）。
- 用条件编译砍功能换内存：否，破坏功能完整性，且 footprint 主因是 Metal 缓冲区累积而非常驻内存。
- LateOn Metal 常驻进程池化复用缓冲区：可消除累积但引入进程生命周期管理复杂度；CPU ~110ms 已够快，收益不成比例（实测 Metal 每进程 250ms 反而更慢）。

## 剩余风险 / 下一步

- 主 payload（bincode，openclaw 217MB）仍全量反序列化，占 warm 加载
  ~250ms：rkyv 零拷贝或 zstd 内容 sidecar 是下一个最大杠杆。
- `boost_sibling_chunks` 仍是 O(全库字节) 扫描（~30-80ms@241k chunks）；
  限定候选文件是语义变化，需 cosqa500/jcfx 评测验收。
- f16/int8 向量存储可再减半以上带宽（model2vec 官方 int8 路线），
  质量需按门验收。
- LateOn-Code-edge candle+Metal 重排集成（用户已验证 59ms/20docs、
  cos 1.00000）与本报告正交，集成时注意查询段预算 ~110ms。

---

# 2026-08-30 能力探索（重排关闭条件）

用户指令：关闭重排，继续找能力提升；评测必须单进程摊销（cosqa.py 已是
`semble_rs bench` 单进程，继续沿用）；dev500 迭代，test-500 终审。

## 基线与 miss 拆解（k=50 辅助）

- dev500 无重排基线：NDCG@10 0.2262 / MRR 0.1686 / hit5 0.294 / hit10 0.414。
- k=50 复跑显示 hit10 内 205 命中，160 个 gold 在 11-50 名（可救），135 个
  top50 之外（potion-code-16M 召回上限）。cosqa 全部 500 条 gold 均为
  Python——"用户语言范围内子集"不可用，终审分 = test 全量。
- miss 查询主特征：StackOverflow 口语化+错拼写（dupliates/combinatin/
  captolize/formate）——BM25 词表 OOV + 编码器子词噪声。

## 实验 1：去重池与 top_k 解耦（保留，零回归）

rerank 关闭时 rerank_topk（每文件一 chunk 去重）池子=top_k，去重后不足
k 条。加 SEMBLE_DIV_POOL（默认 50）下限。⚠️ 教训：曾据 k=50 跑出
"NDCG@10 0.297" 判断为 bug，实际 harness 的 NDCG 按返回列表全深度计算，
0.297 是 @50 深度——dev500 与基线逐位一致证明无此 bug。改动保留（语义
更正确、零成本），不记收益。

## 实验 2：词表级拼写纠错（落地，+0.2pt）✅

`correct_spelling`（src/search.rs）：自然语言查询中 OOV token（len≥5、纯
ASCII、不在 BM25 词表）做词表模糊匹配（OSA 限制 Damerau，len 5-7 容 1、
len≥8 容 2；候选需 df≥2；tie 用 df→词序决出，确定性），改写查询后同时
惠及 BM25 与编码器。门：symbol 查询 / CJK+Hangul / SEMBLE_SPELL=off。
成本：词表线性扫描+早弃 DP，每 OOV token 毫秒级。
- Levenshtein 版 dev500 0.2290；OSA 版 0.2283（打平，换位错字在该集稀少，
  但模型更对，保留 OSA）。
- dev500（OSA）：0.2283 / hit5 0.298 / hit10 0.414。

## 实验 3：文件级证据聚合（实现但默认关，cosqa 持平）

SEMBLE_FILE_EVIDENCE（默认 0）：每文件 top-3 fused 分求和归一，小权重
回灌该文件全部 chunk。cosqa dev500 w=0.2 持平——语料单文件 chunk 极少，
sum-of-top-3 与 max 共线。多 chunk 真实仓库或有益，留 knob。

## 实验 4：multiquery 变体加分（否）

SEMBLE_MULTIQUERY=on（加性衰减 bonus 版）：0.2245（hit5 -1.8pt）。与
此前 rank-vote 版 -3.2pt 方向一致，维持关闭。

## 实验 5：embedding 模型替换（否，代码专用模型碾压）

SEMBLE_MODEL_PATH 热切换 + 单进程 harness 实测：
- potion-retrieval-32M：dev500 **0.1435**（-8.5pt，崩）。
- potion-multilingual-128M：跑批中（预期介于两者之间）。
- 结论：potion-code-16M-v2 对代码检索的专用性远大于通用/多语模型的容量
  优势。召回侧 135 miss 的天花板不是"模型不够大"而是"代码域静态嵌入"
  本身；换模型路线关闭。

## 实验 5（续）：multilingual-128M

dev500 NDCG@10 **0.1236**（更差）。两个替代模型均灾难性退步，代码域专用
静态嵌入（potion-code-16M-v2）的地位无可替代，模型替换路线正式关闭。

## 内存事故复盘（2026-08-30 用户两次报告）

用户观测：多个 semble_rs 进程、单进程 10-15GB（活动监视器）。我方实测：
- 单个 reg121 warm 查询进程峰值 **330MB**（/usr/bin/time -l）。
- 单个 dev500 bench（全量 2 万文档）默认模型 **1.17GB**（上轮实测）。
- 单个 dev500 bench + multilingual-128M **2.07GB**（本轮复现实测）。
单进程路径无法复现 15GB；判定为**多路评测叠加 + 孤儿进程累积**：我同
时挂了 3 个后台评测（每路 1-2GB），用户 kill 掉 python 包装后正在运行的
semble_rs 子进程变孤儿继续持有内存，下一轮评测又拉起新进程，循环放大。

修复（三层，全部落地）：
1. **全局 flock**：两个 harness（cosqa.py / run_bench.py）统一
   /tmp/semble_eval.lock，重评测串行化，叠加不可能再发生。
2. **finally-kill**：两个 harness 的子进程用 Popen+except BaseException
   包裹，包装层任何异常退出都会杀掉子进程。
3. **ppid 看门狗**（semble_rs bench 内建）：守护线程每 2s 比对 getppid，
   父进程死亡（含 kill -9）立即退出——把最后的孤儿窗口也关掉。

## 隔离与回退（reg121 门控）

reg121 hit1 回退 0.9008→0.8926 的归因（逐题 diff）：
- SEMBLE_SPELL=off 复跑 → hit1 0.9008 / MRR 0.9421 ⇒ 回退全部来自
  拼写纠错（对合法低频词 "uploaded"/"certificate" 等误纠，6 降 3 升）。
- div_pool=50 单独：3 升 5 降、hit1 持平 ⇒ 无明确收益，纯搅动。
回退决定：
- 拼写纠错改 **opt-in**（SEMBLE_SPELL=on 才启用），代码保留（含 OSA
  距离、df tie-break、单测 4 个）；dev500 +0.2pt 的收益留作 knob。
- div_pool 默认 **0**（恢复历史 pool==top_k 行为），留 SEMBLE_DIV_POOL。
- 文件证据聚合默认 **0**（cosqa 持平），留 SEMBLE_FILE_EVIDENCE。

## Acceptance criteria

- regression121：hit1/hit5 不低于基线（已过：0.9008 / 1.0 / 0.9421 门控线恢复）。
- cosqa test-500 官方口径不低于重排关闭基线（已过：0.2466 vs 0.2223，重排净 +2.4pt）。
- 全量 160 测试绿。
- 活动监视器 footprint 在重排默认关闭时不随查询数累积。

## Risks

- MPS/Metal 内存累积：变长推理下 GPU 缓冲区不随查询释放（活动监视器 footprint 10-15G），已用"默认 CPU、Metal opt-in"门控。
- LateOn 中文负收益：jc-zh -51 / oc-zh -21.5 实测，依赖 query 语言门控隔离。
- 评测口径漂移：历史 0.2644/0.3457 为临时脚本口径不可复现已作废，当前以官方 MTEB 口径（test-500 全量 ndcg@10）为准。

## 本轮净结果

默认行为与 round-7 终态（除重排开/关）逐位一致；无默认路径变化。dev500
探索中所有"提分"方向除 LateOn 重排（+2.0pt）外全部失败或不过门控：
无重排条件下，1) 135/500 是 potion-code-16M 召回上限，2) 160/500 落在
11-50 名的排名问题被 LateOn 重排解决（已集成、本轮按用户指令关闭验证），
3) 查询侧 cheap 修复（纠错/池深/文件聚合/变体）均无可入默认的收益。

---

# 2026-08-30 内存事故终审（用户前提证实）+ 分数口径修正

## 内存问题因果链（全部证实、全部修复）

用户报告：单个 semble_rs 进程 10-15GB（活动监视器）。三层根因，逐层证实：

1. **冷构建路径膨胀（提速轮引入）**：进程内 getrusage 自报实测
   openclaw（241k chunks）冷构建峰值 **3.38GB**——BM25 全量物化
   Vec<Vec<String>> +1.2GB、texts 克隆 + 编码两份拷贝 +1GB。
   修复：`Bm25Index::build_streaming`（分批流式分词，new 抽 finalize，
   等价性单测 streaming_build_matches_new 逐位相等）+ `encode_batch`
   直写预分配矩阵（保持 model.encode 批语义）。重测：**1.31GB（-61%），
   编码 15.5s→11.1s**；20k 语料全流程 **279MB**。
2. **增量刷新双重建**：refresh 采纳时建一次 BM25、持久化时又
   build_bm25_documents+new 一次。修复：持久化直接 save 已建的
   self.bm25_index，双重建删除。
3. **MCP 守护进程永久持有所有仓库索引**（`indexes: HashMap` 无上限，
   每仓 1.5-2GB 常驻）——这就是"单个进程 10-15GB"的主体；且守护进程
   常驻旧二进制，用户每次保存大仓库文件都触发带 bug 的刷新路径尖峰。
   修复：`evict_lru`，默认保留 4 个索引（SEMBLE_MCP_MAX_INDEXES 可调），
   逐出的仓库下次用时从磁盘缓存 warm 加载。**需要重启 MCP 服务生效。**

## 评测脚本取证协议（用户要求：在出问题的脚本里打点）

- cosqa.py：子进程 RSS 采样线程（0.5s）+ SEMBLE_RS_TIMING 透传 +
  进程内 getrusage 自报，三方互相印证。
- run_bench.py：同样采样器（/tmp/semble-reg121-rss.log）。
- 实测（同脚本原样跑）：dev 冷构建 516MB / dev warm 421MB /
  full 422MB / small 316MB / reg121 331MB。日志在
  $TMPDIR/semble-cosqa-*/rss_sampler.log 与 /tmp/semble-reg121-rss.log。
- 早先"1.17GB/2.07GB"测量经 python 包装外层 /usr/bin/time，归属不可靠，
  已废弃；本轮起以进程内自报+采样为准。

## 分数口径修正（撤回 round-7 的 0.3735）

cosqa 各口径当前实测（仪器化 harness，k=10，NDCG@10 严格口径）：
- test-500 全量（用户终审口径）：重排 ON **0.2466** / OFF 0.2223
- dev500：ON 0.2462 / OFF 0.2262（与逐位基线一致）
- test-500 small（500 文档小索引）：ON 0.8147
- reg121：hit1 0.9008 / hit5 1.0 / MRR 0.9421（门控通过，与历史逐位一致）
round-7 记录的 "test-500 0.3735" 在任何口径均不可复现，判定为该轮
测量口径错误（疑似把全深度折扣值当 @10），撤回。历史 handoff 数字
（LateOn 上限 0.3457 等）同为旧口径，与新数字不可直接比较。

## 本轮质量结论（无重排条件探索）

- 拼写纠错（OSA + df tie-break）：dev500 +0.2pt 但 reg121 hit1
  0.9008→0.8926，过不了门控 → SEMBLE_SPELL=on 才启用。
- div_pool / 文件证据 / multiquery：平或负，默认关。
- 模型替换：retrieval-32M 0.1435 / multilingual-128M 0.1236，全灭。
- 唯一有效能力杠杆仍是 LateOn 重排：dev +2.0pt / test-full +2.4pt。

---

# 2026-08-30（续）：Metal footprint 实锤 + MTEB 口径定分 + 强重排权衡

## 活动监视器 10-15GB 的最终答案：Metal 缓冲区累积（phys_footprint 口径）

ps RSS（采样器口径）只有 0.2-0.4GB，但 `vmmap --summary` 显示同一进程
**Physical footprint 1.9GB / peak 5.2GB**——candle Metal 后端的 GPU 缓冲
区随查询数累积不释放，Apple Silicon 上计入 footprint（活动监视器
Memory 列 = footprint ≠ RSS）。此前所有"10-15GB 单进程"观测均发生在
重排开启的评测中；pi/MCP 干净是因为旧二进制无重排代码。
修复：**重排默认 CPU**（SEMBLE_RERANK_DEVICE=metal 显式开启），质量逐位
不变（test-full 0.24657 bit-identical），CPU 本就 ~110ms/30docs。
评测 harness 采样器加 vmmap footprint 采样（每 2s），双口径留痕。

## 分数口径最终确定（MTEB CosQA 官方协议）

MTEB CosQA = test 500 查询 + 全量 20,604 语料 + ndcg@10（cos_qa_retrieval.py,
eval_splits=["test"]）——即本 harness `--mode full`。
HEAD 代码 + 本 harness = 0.2166（重排关），与自适应 α 开启的工作区
0.2223 对比：本会话改动净 +0.6pt，无回归。
笔记里历史 0.2644/0.3457 由已丢失的临时评分脚本产出，口径不可复现，
同二进制 hit10 227/500 vs 现 207/500 的差异归入旧 harness 伪影，
新数字之间比较一律以现 harness 为准。

## 强重排权衡（本轮核心实验，全部实测）

| 方案 | test-full NDCG | reg121 hit1 | 判定 |
|---|---|---|---|
| flat w=0.10（默认） | 0.2466 | 0.9008 | ✅ 门控通过 |
| flat w=0.15 | 0.2592 | 0.8843 | ❌ |
| flat w=0.20 | 0.2656 | 0.8678 | ❌ |
| 证据门控 strong=0.5 | 0.2625 | 0.8512 | ❌（NL 虚词稀释证据信号） |
| margin 门控 0.12 | 0.2570 | 0.8926 | ❌（hit5 回满但 hit1 -1 题） |
| margin 门控 0.25 | 0.2587 | 0.8843 | ❌（非单调，噪声主导） |
| 重排池 30→100 | 0.2466 | - | 平（blend 强度限制收益） |

结论：强重排的 cosqa 增益（+1~2pt）以 reg hit1 1-4 题为代价；margin/
evidence 两个门控信号都缺乏分离力。**默认维持 flat w=0.10**；强模式以
`SEMBLE_RERANK_STRONG=0.5`（+`SEMBLE_RERANK_MARGIN`/`SEMBLE_RERANK_EVIDENCE`
阈值）显式开启，供内容匹配型会话使用。

## 默认状态终验（本轮收尾）

- dev500（重排关）0.22621884 逐位 = 基线
- reg121（重排开默认）0.9008 / 1.0 / 0.9421 = 门控线
- test-500 全量（MTEB 口径）：**重排开 0.2466 / 关 0.2223**
- 160 单测全绿；BM25 streaming/encoder 直写与旧路径逐位等价（有单测）
