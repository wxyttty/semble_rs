# Agent Note: 查询意图分区——符号/结构型查询自动注入 navigate 候选

Status: rejected — 实现后在 regression121 上 hit1 从 0.9008 跌至 0.7934（-10.7pt），经反复调参无法修复，按质量门纪律撤销代码并转 rejected

## Problem

"找 X 的定义/调用方/实现"这类结构型查询，向量检索的失败模式是
伪召回——匹配到"详尽提到该符号"的 doc/测试/示例 chunk，而非真正
的定义与引用位置。项目已有 `navigate`（语法树元数据，精确事实），
但分区靠 agent 自选工具；agent 忘记 navigate 时结构型查询落到
search，得到伪召回。

## Proposal

入口意图判别 + navigate 候选注入：`search_hybrid` rerank 阶段，
用 `chunks[].symbols` / `calls` / `bases`（navigate 数据源）识别查询
提到库内符号时，把定义 chunk（1.5×）/调用方（0.3×）注入候选池。
含 `SEMBLE_INTENT_INJECT=off` 开关（默认 on）、`is_symbol_query`
时幂等跳过。

已实现组件（后撤销）：
- `boosting.rs::intent_symbol_candidates`：从自然语言查询提取符号候选
  （IDF 过滤 + 提问词停用 + ≤5 个上限）；
- `search.rs::inject_symbol_facts`：definition tier（1.5×max，允许
  `max()` 抬升）+ mention tier（0.3×，只注入不抬升）；
- 接入 `search_hybrid`，env gate 控制。

## Alternatives considered

实现与验证中做过三次调参，均无效，记录以防重犯：

### Why not 1.5× 激进 def_boost + max() 抬升？
首版。definition 对"候选池中已有低分的声明 chunk"用 `max()` 抬到
1.5×当前最高分。regression121 hit1=0.7934（-10.7pt），主要伤害
集中在 gin 的 architecture 类查询（0.8667→0.6667，-20pt）。

### Why not mention 只注入不抬升？
第二版。mention tier 改为"只在缺失时注入、绝不抬升已排名 chunk"
（修复 gin `register`/`handle` 误判）。hit1 仍是 0.7934——证明伤害
完全来自 **definition 的 `max()` 抬升**，与 mention 无关。

### Why not 收紧 definition 判定？
尝试过"definition 只对候选池已有语义分的 chunk 生效"（不注入全新）。
但根因不是"注入陌生 chunk"，而是**chunking 结构问题**：gin 的
gins.go 等文件把几十个函数定义合并进一个 1500 字符大 chunk，该
chunk 天然含大量符号（Use/Routes/Run/New...），注入对它们**批量
命中**。任何以"chunk 声明了候选符号"为条件的注入，都无法区分
"目标符号的真正定义"与"同 chunk 顺手声明了别的符号"。这是结构性
缺陷，调参不可修复。

### Why not 只对精确单一符号查询注入？
那退回到 `is_symbol_query` 的已有 3× definition boost 路径，
与本方案"自然语言问法也生效"的初衷冲突，无增量价值。

## Acceptance criteria（未达成）

- 原计划：regression121 不劣化 + "where is resolve_chunk implemented"
  的定义 chunk 进 top-3。后者达成（1.0000 排 top-1，注入前在 top-5 外），
  但前者 **hit1 -10.7pt 重大回归**，未满足"质量门不劣化"硬纪律。
- 撤销代码后：回归门回到基线 hit1=0.9008/hit5=1.0/ndcg5=0.9371。

## Consequences

- **教训**：以"chunk 声明了查询中的罕见标识符"作为注入条件，在
  合并式 chunking（一个文件多个函数定义挤进单个 1500 字符窗口）的
  仓库上系统性失效。这是 chunking 粒度问题，不是 signal 设计能
  修复的。未来若重试，须先解决"一个 chunk 声明多符号时如何判定
  '查询真正指向的那个符号'"——可能需要 chunk 级 symbol→line 映射
  已存在（`symbol_lines`），但"哪个符号是查询的主语"仍需更强判别。
- 代码已撤销，无残留。note 留作"测过的败例"，防止在同类假设
  （符号注入 / chunk 声明即目标）上重犯。
- `resolve_chunk` 案例本身证明语义注入对**单一符号、语义强命中**
  的查询有真实收益（top-1 达 1.0000），但被 gin 类批量声明仓库的
  副作用淹没——收益场景与伤害场景重叠，无法用阈值分离。

## Testing

- 单元测试（已随代码撤销）：`inject_symbol_facts` 定义/调用注入与
  符号查询幂等；`intent_symbol_candidates` 停用词/IDF 过滤。测试在
  撤销时一并移除。
- regression121 ON vs OFF（权威）：on=0.7934/0.9669/0.8696/0.8747，
  off=0.9008/1.0/0.9421/0.9371。伤害集中在 gin architecture 类。
- 单仓库诊断：gin"how routes are grouped and register"注入把
  gins.go:124-142（含 Use/Routes/Run 的合并声明 chunk）抬到 top-1，
  挤掉 target routergroup.go（off=1→on=2）。该 chunk 注入 off 时
  本就 1.0000——即注入把语义本就强的 chunk 顶到不该有的最前。
