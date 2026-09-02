# Agent Note: MTEB/CoIR 评测矩阵扩展(BEIR harness + 第一梯队实测)

Status: implemented

## Problem

现有评测矩阵：NL→code 短查询（cosqa python）、精确符号（reg121）、
CJK（jcfx-zh + CJK 别名）、长 issue（SWE-Explore）、结构（archify）。
用户问 MTEB leaderboard 还有哪些适合测本项目，以及 CoIR 是否合适。
要从 MTEB 检索任务里筛出（a）测得到本项目独有能力（混合检索/启发式/
file 级索引）、（b）数据可本地文件化、ground truth 可用、成本可控、
（c）与现有 harness 可复用的任务，并实跑出基线。

## Decision

- **新建通用 BEIR harness** [scripts/eval/beir_eval.py](../../../../scripts/eval/beir_eval.py)：
  支持任意 HF 上 BEIR 三件套（corpus/queries/qrels）数据集，兼容两种布局
  （Bright/CSN 的 `{subset}-{role}/` 前缀式 + CoIR 单件套的扁平 `corpus/`
  式）；语料文件化为 `<doc-id>.<ext>` 让 semble_rs 当真实仓库索引；
  `--force-ext`（代码语料无 language 列时指定语言扩展名，走 tree-sitter
  而非 markdown 切块）、`--limit`（大查询量语料的均匀子采样）、内容寻址
  跳过（不重写已存在文件，保住 index cache）。单进程 bench，复用 cosqa.py
  的 eval 锁。
- **CoIR 就是 MTEB 的 code-retrieval 家族**（arXiv 2407.02883，10 子任务，
  MTEB `--benchmark CoIR` 直接跑），且 **CosQA 本身是 CoIR 子任务**——
  本项目已长期在跑 CoIR 的一个成员。结论：CoIR 适合作为"第一阶段检索器
  跨语言/跨域泛化"的评测，但**不适合作为主能力指标**（见下）。

## 实测结果（本机 release 二进制，2026-09-02）

第一梯队（MTEB 代码检索，全部完成）：

| eval | n | ndcg10 | mrr | hit5 | hit10 | 说明 |
|---|---|---|---|---|---|---|
| Bright-Stackoverflow | 117 | **0.1222** | 0.1847 | 0.274 | 0.316 | 推理检索，符合"BRIGHT SOTA 也仅 ~0.2"预期 |
| CSN-go | 1000 | 0.7678 | 0.7229 | 0.850 | 0.908 | |
| CSN-python | 1000 | 0.7400 | 0.6852 | 0.840 | 0.912 | |
| CSN-ruby | 1000 | 0.6774 | 0.6216 | 0.779 | 0.852 | |
| CSN-php | 1000 | 0.6420 | 0.5776 | 0.765 | 0.842 | |
| CSN-javascript | 1000 | 0.6127 | 0.5595 | 0.704 | 0.779 | |
| CSN-java | 1000 | 0.6014 | 0.5459 | 0.699 | 0.776 | |

CoIR 抽样（部分完成）：

| eval | n | ndcg10 | hit10 | 状态 |
|---|---|---|---|---|
| CosQA full（既有） | 500 | 0.232 | 0.422 | ✅ 长期基线 |
| CodeTransOcean-Contest | 221 | 0.5974 | 0.706 | ✅ code→code(C++) |
| CodeTransOcean-DL | 180 | 0.2858 | 0.733 | ✅ NL→py(框架API)，多gold |
| AppsRetrieval | 500(sub) | 0.0283 | 0.050 | ✅ NL题面→py，见 Risks |
| StackOverflowQA | — | 未跑完 | — | 3.4s/query，impractical 全量 |
| Bright-Leetcode | — | 未跑 | — | 413k docs，主动跳过 |
| SyntheticText2SQL | — | 未跑 | — | 105k SQL，未启动 |

## 关键性能发现（独立于评测正确性）

`SEMBLE_RS_TIMING` 定位：**编码/语义/BM25 各 <3ms，但 `q_heuristics`
阶段在大 flat 语料上 2.2s→7.2s 且逐查询增长**。AppsRetrieval 8765 长
解答（多 chunk/文档 → 候选文件集大）时 heuristic 打分（per-candidate-file
的 path/filename/identifier 族）成为绝对瓶颈，单查询 ~3.4s，全量 3765
查询不可行（故子采样）。cosqa full 20k 单-chunk 文档不触发（候选文件
少）。reg121/cosqa 的 warm 单查询 7ms 与之一致。**这是启发式阶段的一个
真实性能项，非 eval bug**（gold 匹配经 d5001→d5001.py 验证正确）。

## Alternatives considered

- **CSN 用 markdown 切块**：首版 harness 因 GitHub URL doc-id 抓错扩展名，
  语料全标 `.md`，tree-sitter 没生效；已用 `--force-ext` 逐语言修正重跑
  （数字变化 <0.02，因多数 CSN 文档短到单 chunk，但方法论修正必要）。
- **跑全量 AppsRetrieval/StackOverflowQA/BrightLeetcode**：3.4s/query ×
  数千查询 = 30min~数小时；大语料（leetcode 413k）冷索引 + 查询更不可行。
  用 `--limit` 子采样取代表性数字，全量留作可选。
- **CoIR 当主指标**：否。CoIR 语料是扁平代码片段（函数/解答/文档），
  不触发本项目最大差异点（依赖图、树结构、多文件覆盖、路径启发式）——
  CosQA 早已证明文件级启发式在此类语料上 flat。CoIR 测的是第一阶段
  检索器（嵌入质量），不是工具（结构/图）；作跨语言/跨域泛化探针有价值，
  作 headline 会误导（静态 16M 模型本就在模型榜分布之外）。
- **跑全部 8 个非-cosqa CoIR 子任务**：CodeFeedbackMT(66k)/ST(121MB)、
  Text2SQL(105k) 成本高且各有领域偏移；先取 3 个代表（CodeTransOcean×2
  覆盖 code→code 与 NL→框架API，AppsRetrieval 覆盖长题面难题）。

## Consequences

- 通用 BEIR harness 落盘，一条命令可复现任意 MTEB/CoIR/BEIR 代码检索
  子任务的本地基线（`python3 scripts/eval/beir_eval.py --dataset ...
  --subset ... --force-ext ... [--limit N]`）。
- 第一梯队基线锁定：CSN 6 语言 0.60–0.77（go/python 最高，java/js 最低），
  与"tree-sitter 成熟度 + 语料规模"一致；Bright-SO 0.122 确立"推理检索
  会输"的基线，防止未来误读为回退。
- 暴露两个后续项（未在本次实施）：(1) `q_heuristics` 大语料性能；
  (2) AppsRetrieval 类长题面 NL→code 的低检索质量（0.028）是否可归因到
  focused_view 或候选爆炸——需单独诊断，不在评测任务范围。
- 第二梯队/剩余 CoIR 大任务按成本主动跳过或子采样，符合"先抽样后全量"
  的评测纪律。
