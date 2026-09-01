# Agent Note: 缓存治理——bm25 sidecar 误判修复 + 同 root 旧版本条目清理

Status: implemented

## Problem

对本机缓存目录（~/Library/Caches/semble_rs，1.0GB / 273 文件）的实测
审计发现 `cleanup_orphans` 两个问题：

1. **bm25 sidecar 被当独立条目**（正确性隐患）：清理逻辑用
   `name.ends_with(".bin")` 匹配候选，`index-*.bm25.bin` sidecar 也被
   当作独立条目。它从不写 meta.json，靠"无 meta → keep"分支侥幸存活
   ——靠巧合而非设计。若未来 sidecar 加元数据或匹配规则改动，主
   payload 清理时 sidecar 会被漏删或反向误删。
2. **同 root 旧版本条目永不清理**（磁盘泄漏）：模型升级、scope 切换、
   embed_input_ver 变化各生成新 cache 键，旧条目残留。实测 47 root /
   68 payload（平均 1.4 版本/仓库），bench 仓库每个 3-4 版本。旧条目
   的 root 目录仍在，"root 不存在 → 删"永远碰不到它们。

## Decision

`cleanup_orphans` 重构为两遍扫描（仍在 6h 节流 sweep 内）：

1. **候选收集**：`index-*.bin` 且**排除 `.bm25.bin`** —— sidecar 与
   embeddings.f32le 一样只随主 payload 一同删除，不再作为独立候选
   依赖"无 meta → keep"巧合；
2. **同 root 去重**：meta.json 的 root 分组，payload mtime 为权威新旧
   判定（meta 与 payload 同批原子写，用 payload 简化），同 root 多条目
   只保留 mtime 最新一套（bin + f32le + bm25.bin + meta.json 同删）；
   单条目 root 行为不变；无 meta 的条目不再进入 root 分组（也不被
   orphan 逻辑误删，保持 legacy 宽容语义）。

## Alternatives considered

- **不修（靠巧合）** — bm25 sidecar 存活依赖隐式行为；旧版本条目随
  每次格式升级持续累积。
- **LRU/全局容量上限** — 需配额配置与全局排序；同 root 去重是明确
  无争议子集，先做。
- **写入端记录"被替代旧键"** — 写入端复杂化；sweep 端按 root 分组
  无需写入端配合。
- **CACHE_VERSION bump 清全部** — 一次性但每次 bump 重付，且 scope/
  模型类多键仍累积。

## Consequences

- 真机实测：sweep 前后 payload 68→**16**（-76%），缓存
  1.0GB→**726MB**（-274MB，-27%）。同 root 旧版本 + 失效临时目录
  （cosqa temp 仓库）两类垃圾同时清走；openclaw 等活跃条目保留。
- 正确性：bm25 sidecar 与 payload 的生命周期正式绑定，不再依赖
  隐式分支。
- 风险兑现说明：`--content code` 与 `--content all` 同 root 双条目
  场景下旧者被删——下次使用冷建重建（一次性），这是治理的预期语义。
- 已知边界：同秒写入的双条目 mtime 无法区分，保留其一即可（语义
  等价）；无 meta legacy 条目继续宽容保留（等自然老化）。

## Testing

- 单测 3 个（cache::tests）：`superseded_same_root_entry_is_pruned_newest_kept`
  （双条目去重 + 四文件同删 + 新者保留）、`single_entry_root_is_untouched`、
  `bm25_sidecar_is_not_treated_as_standalone_candidate`。
  `cargo test --lib` 181 全过（178 + 3）。
- 真机：删 `.last_cleanup` marker 强制触发 sweep，payload 68→16、
  磁盘 1.0GB→726MB；随后本仓库 warm 查询 `disk_cache_hit=1` 不受影响。
- 回归门：regression121 hit1=0.9008 / hit5=1.0（与基线一致）。
