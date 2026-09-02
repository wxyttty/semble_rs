# Agent Note: CJK 查询文件名别名变体（离线近似 OCE 的 LLM 查询改写）

Status: implemented

## Problem

100-query 基准中 korean 类 R@1 仅 30%（exact_symbol 97%、nl_feature
75%）。根因（search.rs 注释已记录）：静态代码模型（potion-code）的
CJK 语义通道最弱，CJK 查询已显式走 `alpha_weight`（不信语义通道），
只能靠 BM25 + expansion——而「검색 결과 점수 필터링」「版本变更历史
在哪里」这类查询与英文文件名（`search.rs`、`CHANGELOG.md`）无表面
token 交集，BM25 也够不着。

OCE 用 LLM 改写解决此问题（prompt 策略 1：生成真实文件名变体），但
semble_rs 无 API key 约束，需要离线近似。OCE 路径索引的
`EXTENSION_SEMANTICS` 证明了「扩展名→类型语义」表是**通用世界知识、
跨仓库可泛化**，不是单仓过拟合。

## Decision

两层机制，均复用/扩展现有 MULTIQUERY 与 artifact-injection 基建：

- **`CJK_FILENAME_ALIASES` 表**（search.rs）：8 个通用概念条目
  （变更/许可/贡献/配置/构建/测试/安装/架构），每个含触发词
  （中/韩）、文件名词干、可选扩展名映射。只含通用世界知识，
  无单仓先验（OCE EXTENSION_SEMANTICS 同款泛化契约）。
- **变体通道**：`query_variants` 对 CJK 查询追加别名词干变体，
  走现有 MULTIQUERY 加性衰减融合（bonus 只破平局不逆序）。
- **artifact-injection 扩展**：别名概念把词干并入受限 BM25 pass
  的 token 集、概念映射的扩展名激活与英文 artifact 同款的
  floor 注入（best_other×0.6，rerank 内）+ rerank 内同扩展名
  slot-penalty 豁免（`rerank_topk` 的 artifact_exts 并入 alias exts）。
  实现上：`artifact_intent_extensions(query).or(alias_exts)` 参数化，
  注入 token 集单独 append stems，不污染主查询 tokens
  （曾试过把 stems 直接加入主 tokens，evidence/alpha 计算被
  稀释，实测两候选 combined 归零，已回退）。
- 开关 `SEMBLE_CJK_ALIAS=off` 完全恢复现状。

## 关键实验教训（为何有两次设计回退）

- **MULTIQUERY bonus 不足以拉回 CJK 目标文件**：主 z-score 地图对
  语义通道不认同的候选打负分（实测 CHANGES.md=-0.150），bonus
  （≤0.35）加性叠加不能逆转排序——与代码注释「variants only break
  ties and surface misses」一致。必须用 artifact 式 floor 注入。
- **注入必须在 heuristic 重算的同一量纲上托底**：先试过在
  aggregate 前注入，floor 值被 aggregate 求和与 evidence 重算稀释
  （0.304→0.045）。最终方案是把别名 exts 并入 rerank_topk 内部的
  artifact floor 逻辑（rerank 内既有机制，量纲正确且免 slot penalty）。
- 主 tokens 不动：alias stems 加入主查询 tokens 会改变 evidence
  计算（IDF 均值被稀释到 0），实测两候选 combined 归零全被过滤。
  stems 只进 artifact 受限 pass 的 qset。


## Alternatives considered

- **接 LLM 改写（OCE 方案）** — 违反无 API key 定位；延迟与成本不可控。
- **扩 `expand_query_tokens` 同义词** — 那是 token 级 BM25 扩展，作用于
  内容通道；文件名匹配需要 stem 级信号，且不该对非 CJK 查询全局生效。
- **直接给 path score 加别名通道** — 绕过候选池问题：路径分只作用于
  已进池文件；变体+artifact 注入能拉进新候选。
- **alias stems 加入主查询 tokens** — 实测失败：evidence（IDF 均值）
  被稀释，alpha/融合逻辑被搅动，两候选 combined 归零。已回退。
- **独立 floor 注入块（aggregate 前）** — 实测被 aggregate 求和 +
  evidence 重算稀释（floor 0.304 → 最终 0.045）。已回退，改用
  rerank 内 artifact floor（量纲正确 + slot-penalty 豁免同源）。

## Consequences

- **端到端行为**：单仓验证「版本变更历史记录在哪里」命中 CHANGES.md
  （floor 0.6，不抢强代码命中的首位）；韩文「버전 변경 이력」同样
  命中；「配置文件在哪里」命中 config.yaml（1.0）；无 config 目标时
  不注入（无 false positive 源）。
- **基准零影响**：regression121（alias_on）剥去计时字段与 baseline
  bit-identical（hit1=0.9008/hit5=1.0）；cosqa dev500 ndcg10
  0.23499 逐位持平。英文/非概念查询完全不触发（contains_cjk_or_hangul
  门 + 概念词门双重限制）。
- 对基准 korean 类（R@1 30%）的改进需真实基准仓库重跑 100-query
  集（eval_set_100 的项目在旧盘，本机未复现）；本次验证的是
  机制可达性与零回归。
- 197 单测全过（含 alias 变体生成、query_variants 集成、CJK 门控 3 个新测）。
- 成本：每查询一次 O(条目数×标记词) 的 contains 扫描，可忽略。

## Testing

- 单测：CJK 查询生成预期变体；纯英文查询不受影响。
- 100-query 风格对照：korean/acronym 类 R@1、MRR 前后对比（eval_set_100
  在 docs/，若不可复现则用 regression121 + 构造 CJK 用例）。
- regression121 门禁：hit1/hit5 不低于 baseline（英文任务应零影响）。

## Alternatives considered
