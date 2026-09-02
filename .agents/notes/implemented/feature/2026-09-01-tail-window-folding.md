# Agent Note: 切窗尾块折叠（min-chunk folding，借鉴 OCE CastChunker）

Status: implemented

## Problem

`chunking.rs::split_oversized_chunks` 按行对齐切 750 字符窗口，但最后一个
尾窗可以是任意小（一个右括号、一行签名）。OCE 的 CastChunker
（`DEFAULT_MIN_CHUNK_CHARS=300`）对同类碎块的处理是折叠进邻居，理由：

- 单独索引的碎块只匹配名字、答不了内容（检索位浪费）；
- 碎块向量是稀释后的主题信号，污染 dense 通道。

semble_rs 的窗口切分同样产生尾窗碎块：一个 800 字符的定义切出
750+50 两个 chunk，后者大概率是函数尾部几行，embedding 质量差，
还会在 `boost_sibling_chunks`/覆盖度选取里占名额。

## Alternatives considered

- **合并后仍须 ≤ 窗口预算** — 多数情况下放不下（前窗已满 750），
  规则形同虚设；放宽到 1.5x 又引入新自由参数。无条件最简单。
- **丢弃碎块** — 丢内容破坏行号连续性（OCE 只对单行超预算才丢弃），
  折叠保住所有行且不破坏 span 不变量。
- **不动 chunking，在检索端惩罚碎块** — 惩罚治标，索引体积/embed
  成本已发生；且碎块在 sibling boost 下仍会浮上来。

## Testing

- 单测：超窗文件切分后无 <300 字符尾窗（除非整文件本身 <300）；
  行 span 仍单调连续、与源文逐字节对应。
- regression121 门禁：hit1/hit5 不低于 baseline。chunk 边界变化对
  短查询基准是低风险扰动，但必须过门禁。
- cosqa ndcg10 对照（现状 vs 折叠），不回退则合入。

## Decision

- `src/chunking.rs`：新增 `MIN_WINDOW_CHARS = 300` 与
  `fold_small_tail()`；`split_oversized_chunks` 末尾调用。尾窗
  <300 字节且至少 2 个窗口时并入前窗；无条件合并（合并上限会引入
  自由参数且多数放不下）。
- 只影响超窗切分的最后一个窗口；非超窗边界不经切分路径，不受影响。
  markdown/vue 路径共用该函数，自动受益。
- 行 span 连续性不变：窗口字节相邻，合并只改前窗 end，
  「chunk 文本 = 声称行范围的逐字源码」不变量保持。
- 单测 3 个（chunking::tests）：小尾窗折叠为 1 窗、大尾窗保持独立
  且窗口字节相邻、折叠后 chunk 文本与声称行范围逐字对应
  （`folded_chunk_text_matches_source_lines` 首版断言丢尾部换行，
  修正为双侧归一化后再比较——chunk 到 EOF 时携带文件尾换行）。

## Consequences

- regression121 门禁逐位持平：hit1=0.9008 / hit5=1.0 / mrr=0.9417 /
  ndcg5=0.938（`results/tail_window_folding.json`）。
- cosqa dev500 逐位持平：ndcg10 0.23499 = 0.23499，mrr 0.1774 =
  0.1774（各跑 2+ 次，A/B 用 git stash 双向重建二进制）。符合预期：
  cosqa 语料是独立短片段，超窗切分几乎不触发——与 scope-chain v2
  的验证边界同型（语料限制，收益集中在真实长文件仓库）。
- 真实仓库收益为间接（碎块减少 → 检索位/embed 预算释放），未单独
  构造验证；风险由不变量单测与两项基准持平兜底。
- 成本：每超窗边界 O(1) 合并；索引体积微降（碎块并入前窗）。
- 注意：CACHE_VERSION 未动——chunk 边界变化对已有缓存是脏的，但
  stamp 里已有 content_hash 层；如果依赖逐字节相同的旧缓存，需
  `SEMBLE_CACHE=off` 冷跑一次。（实测两项基准均走全量重建，无残留。）
