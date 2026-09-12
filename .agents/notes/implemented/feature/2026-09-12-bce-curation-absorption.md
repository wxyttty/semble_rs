# Agent Note: BCE 策展层吸收——去重/合并/骨架化/关系扩展/broad 双模式

Status: implemented

## Problem

better-context-engine（`example/better-context-engine`，Go 服务端 ACE 检索引擎）在排序之后有一整层"策展"编排，是 semble_rs 缺的：结果列表被同内容多路径副本塞满、同文件相邻命中各自成段、探索型查询没有宽覆盖形态、被选代码引用的定义/调用方永远进不了窗口、弱匹配读起来像"找到了"。BCE 的实现依赖外部 LLM 端点（重排/分解/摘要），不能照搬；但其**纯离线的编排与后处理**可以整体移植。

## Decision

以"输出层 → 关系层 → 双模式层"三批落地，全部离线、全部带 off 开关，与既有 env-knob 文化一致：

1. **近重复去重**（`search.rs::dedup_near_duplicates`）：字节级指纹（len+hash）去重；同 basename 且行集 Jaccard ≥ 0.7 的副本限 2 席（BCE dupLineJaccardMin/dupBasenameCap）。rerank 池加宽 `DEDUP_POOL_EXTRA=8` 让去重回填而非缩水。`SEMBLE_DEDUP=off`。
2. **相邻合并 + 小片段补全**（`merge_and_pad_spans`）：同文件 span 相距 ≤2 行合并、<6 行片段两侧各补 3 行（BCE mergeGapLines/expandMinLines/expandPadLines）。内容**必须**从真实文件行重切，文件不可读则原样保留——行号永不撒谎。挂在 `SembleIndex::search`（唯一有 root 的层）。
3. **骨架化**（`skeletonize`）：broad 模式下 >28 行的命中保留头 12 行 + ≤10 个含查询词行（CJK bigram 参与），省略段折叠为 `... (N lines omitted, read path:a-b)`。
4. **一跳结构扩展**（`expand_relations`）：用 semble_rs 已有的结构化字段替 BCE 的内容扫描——`calls` 交集找被调定义（最小定义块胜出，≤4）、`bases` 桥接接口→实现（≤2）、跨文件调用方每文件 1 席（≤3）。泛型门控：符号被 >15 个文件调用即基础设施级、跳过。追加项带 `expansion: true` 标志沉底，预算消费者可丢。`SEMBLE_RELEX=off`。
5. **related_symbols 提示**（`related_symbol_hints`）：输出内容引用、语料定义、未展示的符号 ≤8 个，按引用频次排序；定义处数 >4 的通用名（`new`/`fmt`/`fixture`）过滤。CLI 人读模式进 stdout、机器模式进 stderr（保持管道字节稳定），MCP 进 payload。
6. **broad/focused 双模式**（BCE 两段式重排判定的离线替身）：`query_looks_broad`（无标识符形 token）**且**语义头弱（top-1 cosine < `SEMBLE_WEAK_COSINE` 默认 0.20）才进 broad：窗口 ×2（cap 24）+ 骨架化 + manifest 先验。symbol 查询与 CJK 查询豁免弱判定（前者靠精确词法，后者的 cosine 通道不可信）。
7. **manifest 先验**：架构/配置意图查询（双语词表，BCE structuralIntentTerms 原样吸收，含"裸 config 不触发"的教训）或 broad 模式下，注入已知 manifest 文件头块（floor = 0.6×best，≤5 个）。配套：`rerank_topk` 增加 `manifest_exempt` 参数，仅在该先验触发时豁免 manifest 文件的 NON_CODE_PENALTY——否则 0.1 惩罚会把注入项直接删掉（实测 floor 2.83 → 过滤线以下）。
8. **弱匹配自报**（BCE confidence）：语义头弱时 `weak_match: true`，CLI/MCP 输出 "功能可能不在本代码库" 提示。
9. **规则式文件描述**（`create.rs::file_description`，BCE filedesc.go）：约 35 个生态约定文件名的一句话描述**只注入 BM25 文档**，不动 embedding 输入——零缓存失效成本；`sym:` 前缀教训不适用于此，这些是可匹配词汇。

`SembleIndex::search` 返回类型改为 `SearchOutput { results, related_symbols, weak_match, broad }`；`search_hybrid` 返回 `SearchOutcome`。flag 一律 `skip_serializing_if`，缺省即信号，旧 JSON 契约不变。

## Key measured facts

- 注入的 manifest 文件不豁免惩罚时，floor 0.6×best 注入后仍被 `MIN_SCORE_RATIO` 过滤（`[manifest] floor=2.826` 后 Cargo.toml 消失）；豁免后 broad 下 Cargo.toml 升至第 2 位。
- hints 不设定义次数门控时，`new`（`HashMap::new()` 之类的 ident 提取）以最高引用频次居首——纯噪声。
- merge 的单成员组曾把 clone 自带的 match_lines 再 extend 一遍导致行重复 ×2——以行号 Set 去重修复。

## Benchmark verification (oce-benchmark, 2026-09-12)

同 harness（`run_retrieval_eval_semble.py`，Top-1 + nDCG@10，文件级，`--top-k 10`，agent 策略），同一二进制做特性消融：基线 = `SEMBLE_BROAD/DEDUP/RELEX/MERGE/FILE_DESC` 全 off，对照 = 全默认。锁校验通过（cc-switch @40cac1a、flask @22d9247）。

| 基准 | off（基线） | on（对照） | Δ | Top-1 | nDCG |
|---|---:|---:|---:|---|---|
| cc-switch | 61.48 (30.7%) | **67.78 (33.9%)** | **+6.30** | 24→28 | 0.375→0.398 |
| flask | 111.60 (55.8%) | **114.78 (57.4%)** | **+3.18** | 49→51 | 0.626→0.638 |

分类要点：cc-switch `semantic_feature` +3.27（Top-1 2→4）、`architecture_understanding` +1.33、`symbol_location` +1.02；flask `component_location` +1.72、`architecture_understanding` +1.58、`file_exact_match` +1.37。两库 `error_handling` 各小跌（-1.57/-1.37），`call_chain` cc-switch -0.44，是净涨内的小幅回吐。对照历史：v13b-nollm（Sep 9 旧代码树）cc-switch 49.23 / flask 114.35——cc-switch 的 +12.2 里约一半来自本批之前的未提交工作，+6.3 来自本批。CJK-broad 豁免实验（exempt CJK from broad regime）总分与不豁免完全一致（67.78）——broad 实际从未在 CJK 查询上触发（weak_head 对多数查询不成立或查询带标识符），未采用该豁免。

**事故记录（勿重犯）**：本仓库 `git diff` 被 GIT_EXTERNAL_DIFF（sem）接管成语义摘要，加上当时误判 index 里有暂存副本，一次 `git checkout -- src/search.rs` 把整个工作区版本打回 HEAD。靠 dangling stash commit（`git fsck --unreachable` 找回 13:29 的 WIP stash）+ 会话记录重放 8 处后续修复恢复，最终 `cargo test` 238 全绿、release 输出与评测二进制逐字节一致（md5 对拍）。此后在本仓库取"改动前"状态一律用 `git worktree add` 或先 `git -c alias.diff=diff diff > real.patch`，**禁止 checkout 未暂存文件**。

## Round 2 (same day): M1/M2/M3 机制修正与护栏验证

逐题归因 round-1 的回退后落地三个机制修正（均为机制级，非题面适配）：

1. **M1 合并-后-截断回填（bug fix，无开关）**：round-1 的 merge 在截断后执行，同文件片段融合使窗口缩短且尾部 expansion 泄漏进 top-10（实测 Q38/Q48：`SEMBLE_MERGE=off` 时真目标回到榜上）。现在 `SearchOutcome.emitted` 携带窗口大小，search_hybrid 返回池（window+8），index.search 合并后按 emitted 截断——融合腾出的槽位由次优排名回填。
2. **M2 元目录降权（`SEMBLE_META_PENALTY=off` 关闭）**：`.github/` 等 CI/模板基础设施对普通代码问题是纯噪声（Q01 的 top-3 全是 .github/*.yml），套用 test-penalty 模式 ×0.5，查询明确问 CI/工作流时豁免（`META_INTENT_RE`）。
3. **M3 config 形状文件名（`SEMBLE_CONFIG_SHAPE=off` 关闭）**：`*.config.*`/`tsconfig*`/`*.conf.*` 与已知 manifest 纳入 artifact/alias 限定通道（vite.config.ts 是配置文件，尽管 .ts 是代码扩展）；basename 空间的 token 特异性加权（逆频率：`"cargo"` 命中 1 个文件名 >> `"config"` 命中 43 个）替代平权计数，注入 floor 按匹配强度分级；子串锚定（"config"⊂"tsconfig"）只对 config 形状文件启用。

**互锁教训**：M2 初版不生效，因为 `.github/*.yml` 的扩展恰好落在"配置"alias 族里，享受 artifact 豁免 + 0.6×best floor 抬升（实测被顶到 1.0/0.96/0.90）。修复：artifact 豁免与 floor 对 meta 目录文件失效，除非查询有 meta 意图。

**cosqa dev500 护栏的关键教训**：首轮对比得到 round-1 0.1309 vs round-2 0.1259 的"-0.005 回归"，但同二进制重复运行也在两个值间波动（固定 tempdir 复用索引缓存的冷/热差异 + 偶发波动）。CLI 单查询逐字节确定（3 次 md5 相同）。多点重复测量后两二进制均为 0.1259 → **零回归结论成立**；同时证明 ±0.005 是该护栏的噪声地板，小于此的差异不可分辨。

**Round-2 结果**（off=7 开关全关，on=全默认；M1 无开关、在两态同样生效）：

| 基准 | round-1 off | round-2 off | round-2 on | 净变化 |
|---|---:|---:|---:|---|
| cc-switch | 61.48 | 63.81 | **68.90 (34.4%)** | **+7.42**（Top-1 24→28） |
| flask | 111.60 | 113.28 | **114.97 (57.5%)** | **+3.37**（Top-1 49→51） |

M1 单独（两态共用）值 +2.33/+1.68。round-2 on vs round-1 on：configuration_lookup +3.17（Top-1 1→3）、file_exact_match +2.17（1→2）、call_chain +1.16；error_handling −2.05、architecture_understanding −1.44 反向回吐，净 +1.12/+0.19。诚实评估：后两类的回吐未归因到单一机制，继续逐题打磨有刷题风险，按用户要求停在机制层。

**已识别未做**（范围架构限制）：config 形状但代码扩展的文件（vite.config.ts）不在 docs 范围索引里，`file_walker::filter_extensions_scoped` 是扩展名集合架构，按 basename 精细收录需要动 walker 架构，本轮不做。

## Round 3 (same day): CJK 投影质量——壁纸词与稀有词的双向失败

**归因**（SEMBLE_DEBUG_CJK 出口）："系统托盘的实现…" 投影出 `["switch","claude","code","app","codex","json"]`——全壁纸；表内 `托盘 → [app, codex, switch, claude, tray]`，领域词 tray 排 #5 被查询侧 take(2) 截掉。机制：按原始共现次数排名时，应用环境词与一切 bigram 共现，霸占伙伴表。

**修复三件套**：
1. 挖掘侧 **lift 排名**（共现数 ÷ 伙伴自身文件频率）替代计数排名；
2. 伙伴 **df≥2 下限**（单文件 token——"currentcontrolset" 类注册表注释词——lift 恒为 1.0，纯噪声）；
3. 查询侧按"伙伴被几个查询 bigram 共享"排序（tray←托盘 单源优先于 claude←系统/实现 多源），并 **facet-only**：投影不再追加进主查询——追加使伙伴标识符成为 identifier/path 通道的一等证据，一个错伙伴即可劫持排序；作为独立 facet 影响力被 RRF 票数约束。CACHE_VERSION 17→19 强制重建。

**翻车实录（重要教训）**：lift 首版（无 df 下限、投影追加主查询）cc-switch 崩到 37.99（-31）——df=1 稀有词带 lift 1.0 满分占据投影，随机点亮错误文件的标识符通道。单查询冒烟（Q24 tray.rs top-1）完全看不出崩溃——**单题冒烟通过 ≠ 全量安全，聚合评测才是裁决**。

**结果**：cc-switch off 63.81→**70.63**（+6.82，投影独立贡献）；on（发布配置）68.90→**69.57**；flask 不变（中文投影表近空）；cosqa dev500 0.1259→0.1309（≥，无回归）。累计自原始基线：cc-switch 61.48→70.63（35.3%）、flask 111.60→114.97（57.5%）。

**警示**：on/off 出现反转（cc-switch on 比 off 低 1.06）——更好的 CJK 检索让 round-1/2 特性（expansion/merge/broad）的边际贡献转负，特性交互敏感。未按此调默认值（那会是刷题），记录待后续机制级审视。

**已定位未修**：fuse_groups 按 chunk location 投票，同一文件在不同 facet 命中不同 span 时票数被拆分（Q24 facet tray.rs rank0 + 主查询 rank3 的票没有合并，平局按路径序输给 handler_config）——多 span 保留是既有设计决策，改动需权衡。

## Round 4 (same day): 投影改加性 bonus——修 fuse 拆票，on/off 反转消失

**机制**：round-3 把投影做成独立 facet 后，facet 的 RRF 票按 chunk location 记账——投影 facet 把 tray.rs 的**另一个 span** 排到 #1 时，票记在那个 span 名下，与主查询命中的 span 票数互不叠加，还有位置平局按路径序的问题（实测 tray.rs facet#1 仍融合 #4）。修复：投影不再是 facet，改走**加性衰减 bonus**（+0.35 线性衰减，复用 MULTIQUERY 模式）——同文件任一 span 被投影命中即得票，主查询证据不受污染。search_hybrid 增加 `projection: Option<&str>` 参数，变体循环统一承载 multiquery 变体与投影。

**结果**：cc-switch off 70.63→**73.17**（+2.54）、on 69.57→**73.26**（+3.69）——**on/off 反转消失**（on≥off 恢复），Top-1 28→30。类目：semantic_feature +1.65（2→3）、error_handling +1.51（1→2）。flask 不变（无投影表）。cosqa dev500 0.1259（±0.005 噪声地板内，无回归）。239 单测全绿。

**累计（on 态）**：cc-switch 61.48→**73.26（36.6%）**、Top-1 24→30；flask 111.60→**114.97（57.5%）**。

## Round 5 (same day): docs 范围 config 收录 + 冷/热表示一致

**修 2（范围收录）**：`vite.config.ts` 这类"代码扩展的 config 文件"此前无法被 docs 范围索引（`filter_extensions_scoped` 是扩展名集合架构，.ts 属 Code 类）。新增 `file_walker::is_config_shaped_basename`（*.config.*/tsconfig*/*.conf.* 共享谓词，search 侧 manifest 族复用）+ `walk_files_scoped`（docs 范围走 code+docs 扩展超集，逐文件保留 Document 或 config 形状；create 与 source_stamp 两处 walk 对齐，否则增量刷新会误判增删）。CACHE_VERSION 20。

**修 3（冷/热表示一致）**：cosqa dev500 的 ±0.005 "运行间波动"根因不是噪声——同一缓存的**首次调用服务 f32（冷构建内存向量），后续调用服务 i8 去量化向量（热载 `from_mmap_quantized_or_f32`）**，量化精度差系统性翻转边界查询（0.1309 vs 0.1259，两值各出现于不同二进制，实为冷/热差异）。修复：冷构建写完 sidecar 后用与热载相同的构造器加载（`SEMBLE_QUANT` 同门控），同一缓存的首次与后续调用逐位一致。验收：删缓存冷跑与热跑 ndcg 完全相同（0.1259）。

**结果**：cc-switch off 73.17→**79.12**（+5.95）、on 73.26→**78.51**（+5.25），Top-1 30→33；Q05 冒烟 vite.config.ts docs 范围不可见→top-1；flask 不变；cosqa 冷/热等价。**累计（on 态）**：cc-switch 61.48→**78.51（39.3%）**、Top-1 24→33；flask 111.60→114.97（57.5%）。

**警示延续**：on 态仍比 off 态低 0.61（round-4 曾 +0.09）——策展特性在更强 CJK 检索上的边际贡献持续小幅为负，交互机制未定位，继续记录不调参。

## Alternatives considered

- **照搬 BCE 的 RRF 融合全图**：semble_rs 的 z-score 插值融合是有评测依据的既定路线（RRF 在 CosQA 上 -0.5pt），manifest 先验改用既有 artifact-pass 的 floor 注入形态，不换融合机制。
- **LLM 子查询分解 / LLM 术语扩展 / 交叉编码器重排**：需要模型端点，违背单二进制无 key 定位；`query_looks_broad`+弱头判定与 CJK alias 表是它们的离线替身，与 OCE 吸收先例同法。
- **文件描述同时进 embedding 文档**：会让 embed_input_version 失效、全量重嵌；BM25-only 是零成本增量，效果不够再升级。
- **broad 模式同时放宽 per-file cap**：CLI cap=1 已是宽覆盖、MCP cap=2 已合需，无需动 env（避免 MCP 式 set_var/restore 的线程风险）。
- **expansion 用 channels 字段标记**：污染 fts/vector 词表语义，独立 `expansion: bool` 更诚实。

## Consequences

- 收益：多模块副本不再刷屏；同函数相邻命中合成连续 span；探索型查询有宽覆盖骨架形态；agent 拿到 grep 线索与"可能不在本仓库"的显式信号；manifest/配置文件对架构型查询可见。
- 代价：每次 search 多 ≤8 次小文件读（合并/补全）与一轮全语料 `calls` 扫描（fanout 表，~10 万级 map 操作）；`search()`/`search_hybrid()` 返回类型变更波及 4 个调用点与 bench；语义头弱阈值 0.20 是按 potion-code cosine 分布（无关 0.10-0.12 vs 对齐 0.35+）定的，未跑全量 NDCG 评测——`SEMBLE_WEAK_COSINE`/`SEMBLE_BROAD`/`SEMBLE_DEDUP`/`SEMBLE_RELEX` 四个开关保留回退路径。
- 风险：broad 模式在弱头查询上窗口翻倍，token 预算敏感方需靠既有 `line_budget` 收口；manifest 先验在结构意图词表的 FN/FP 未做 zh 评测（词表直接沿用 BCE 实测版本，含其踩坑修正）。
