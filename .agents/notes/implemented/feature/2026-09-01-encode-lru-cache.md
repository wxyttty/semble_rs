# Agent Note: 查询编码 LRU 缓存（重复查询免二次 encode）

Status: implemented

## Problem

`search_hybrid` 语义通路每次调用 `encoder.encode_single`。Model2Vec
虽是静态查表，单次 encode 仍含 tokenizer 分词 + 查表 + 池化（~1-3ms）。
MCP agent 会话中重复查询是常态（重试、多轮同主题探索、focused-view
分支）——相同文本被反复编码，无缓存。

## Decision

`StaticEncoder` 内加 256 条 LRU（`Mutex<VecDeque<(String, Vec<f32>)>>`，
~256KB 上限）：

- **只包 `encode_single`**（查询路径）；`encode_batch` /
  `encode_batch_refs`（索引路径）不缓存——索引输入是海量一次性文本；
- 命中返回克隆，与重算**逐位一致**（排序不可能漂移）；命中即刷新
  recency（VecDeque remove + push_back）；
- `SEMBLE_ENCODE_CACHE=off` 关闭（回滚开关）；
- 键为文本本身：StaticEncoder 持有不可变模型，生命周期内模型不变，
  无失效问题。

## Alternatives considered

- **包在 search_hybrid 层（键=原始 query）** — semantic_text 是 CJK
  扩展 + 拼写校正的产物，在 encoder 层缓存 semantic_text 才能命中
  不同原始 query 的相同投影。
- **磁盘持久化跨进程** — 查询分布高度会话相关，命中率低且引入失效
  问题。
- **为多查询融合分支缓存变体** — 那条路已是负结果默认关。

## Consequences

- 收益：重复查询命中路径 ~1μs（vs 1-3ms encode）；agent 重试与
  focused-view 分支免费。
- 代价：256KB 内存上限；`Mutex` 锁竞争可忽略（查询频度低）。
- 关键保障：命中向量是重算结果的**逐位克隆**，缓存不可能改变任何
  排序——这是它能默认开启的前提。

## Testing

- 单测 2 个（encode_cache_tests）：命中向量与重算逐位一致
  （`assert_eq` 到字节）；`SEMBLE_ENCODE_CACHE=off` 绕过路径同样
  正确。`cargo test --lib` 184 全过。
- 回归门：regression121 hit1=0.9008 / hit5=1.0（与基线一致）。
