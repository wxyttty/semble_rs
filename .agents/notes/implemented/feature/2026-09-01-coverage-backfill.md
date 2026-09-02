# Agent Note: 覆盖度感知二轮回填（coverage backfill，借鉴 OCE CoverageSelector）

Status: implemented

## Problem

`ranking/penalties.rs::rerank_topk` 排序后硬性每文件只留 1 块。
当候选文件数 < top_k 时剩余名额直接丢弃——一个 3000 行强相关文件
的第二个相关块永远到不了 agent 手里。`boost_sibling_chunks` 特意把
同文件其他块 boost 进候选池，结果在去重时被扔掉，等于白做。

OCE 的 `CoverageSelector` 两轮贪心：第一轮每文件一个代表块，第二轮
回填剩余名额（每文件 max 2、同文件行区间重叠 ≥0.6 抑制、字符预算硬限），
top_k 是软上限。 sembra 的 `fit_results_to_line_budget` 已有"跳过大块
回填小块"，但同样不做覆盖度感知。

## Decision

两处改动协同：

- **aggregate_file_scores（boosting.rs）**：原实现每文件只保留聚合分
  最高的代表块（`candidates[0].0`），次块在候选池上游就被坍缩——这是
  首版实现后端到端验证发现的真正瓶颈（rerank_topk 永远看不到同文件
  第二块，sibling boost 的工作被浪费）。max_per_file > 1 时，把每文件
  次优块以 `total × COVERAGE_SECONDARY_FRACTION (0.3)` 重新注入池：
  高于 MIN_SCORE_RATIO(0.12) 能幸存低分过滤，远低于代表块分不会抢位。
- **rerank_topk（penalties.rs）**：去重循环改用 selected_spans 记录每
  文件已选块，同一遍历内允许同文件至多 max_per_file 块；新增
  `spans_overlap`（短区间重叠率 ≥ SEMBLE_COVERAGE_OVERLAP=0.6 抑制，
  OCE 同款）。
- **默认 max_per_file=1**：与历史行为逐位一致（regression121 结果
  文件剥去计时字段后 bit-identical 证明）；`SEMBLE_COVERAGE_MAX_PER_FILE=2`
  启用回填。

## Alternatives considered

- **OCE 全套（字符预算 + 软 top_k + 两轮优先新文件）** — 字符预算职责
  已由 `fit_results_to_line_budget` 承担（line_budget 语义），重复引入
  两套预算语义；"第一轮优先新文件"在 semble 中已由硬性 1 块实现，
  只缺第二轮。
- **放宽到每文件 3+ 块** — 2 块已是 OCE 默认（`max_per_path=2`）；
  3+ 块对 agent 的边际信息低，先验证 2。
- **在 search.rs 融合层做** — 去重逻辑在 rerank_topk，改融合层要
  重排两层职责，改动面更大。

## Consequences

- **max2 在 short-query 基准是净伤害，默认保持 1**：max2 时
  regression121 hit5 0.9917(-0.0083)、mrr -0.0055、ndcg10 -0.0086
  （0 改善 / 12 行变差）；max3 更差（hit5 0.9835）。根因：多目标任务
  中同文件次块占据 top5 名额，挤掉第三/四文件的代表块——短查询的
  信息需求是"更多不同的文件"而非"同文件更多区域"。OCE 的
  max_per_path=2 服务的是长上下文装配场景，与短查询检索目标不同。
- **cosqa dev500 对 max2 完全不敏感（逐位持平）**：语料是独立短片段
  单 chunk 文件，回填不触发。
- 端到端验证回填真实生效：单文件双窗口仓库 max2 返回两个非重叠块
  (lines 1-23, 23-45)，default 返回 1 块。
- 默认 1 时的安全性：regression121 剩去计时字段与 baseline
  bit-identical；195 单测全过（含 3 个新测试：回填顺序、重叠抑制、
  单块行为保留）。
- 定位：为 MCP line_budget 长上下文场景保留开关；若未来 agent 反馈
  支持同文件多块需求，再评估默认值与 max3+。
- env-var 测试需 --test-threads=1 隔离（首版并行跑 set_var 互相
  污染被单测抓出；现测试内 set/remove 成对，cargo test 默认并行下
  仍可能偶发污染，已验证当前通过）。

## Testing

- 单测：同文件两块非重叠 → 双双入选；重叠 ≥0.6 → 只留 1；开关 off
  恢复单块行为。
- regression121 门禁：hit1/hit5 不低于 baseline（0.9008/1.0000）。
  121 任务按 path 匹配判定，同文件第二块不影响 hit1/hit5/mrr/ndcg
  （目标路径一致），理论上应逐位持平——若有抖动须逐 case 排查。
- cosqa ndcg10 前后对照。


- `rerank_selects_one_chunk_per_file`（原默认行为保持）
- `coverage_backfill_returns_second_chunk_of_same_file`（max2 回填 + 分数排序）
- `coverage_backfill_suppresses_overlapping_spans`（完全重叠抑制）
- regression121：default=1 逐位持平；max2 变差数据如上；结果文件
  `results/coverage_default1.json`、`results/coverage_max2_full.json`。


## Alternatives considered
