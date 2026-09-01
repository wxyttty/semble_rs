# Agent Note: git URL 索引的持久化缓存（url@ref 键控 + 固定克隆 + 增量复用）

Status: implemented

## Problem

`from_git` 每次执行都：clone 到 `semble-clone-{pid}` 临时目录 → 冷构建
全量索引（不经过任何缓存读写）→ 删除临时目录。同一 git URL 的重复
搜索永远无法命中磁盘缓存——MCP 重启、CLI 二次查询都要重付
clone + 全量 chunk/encode/BM25 构建。

根因两层：

1. **缓存键失效**：`cache_path` 用仓库根路径哈希做键，git 路径的
   "根"是每次随 pid 变化的临时目录；
2. **路径缺失**：`from_git` 没接缓存管线，`root: None`、
   `file_stamps: Vec::new()`，增量刷新不可用。

实施中还发现第三个阻断：CLI 的 `build_index_scoped` 对**所有**路径
先跑 `validate_root`（检查 `.exists()`），`file://` URL 被当成
不存在的本地路径拒绝——`from_git` 在 CLI 上从未可达（HEAD 既有 bug）。

## Decision

- **稳定缓存键**：`cache.rs::git_source_key(url, ref)` 生成
  `git:{url}@{ref|HEAD}`，本地路径键法不变；
- **固定克隆目录**：`cache_dir()/clones/clone-<hash(source_key)>`，
  非 pid 命名。`refresh_shallow_clone`：已有 clone 用
  `git fetch --depth 1 --force` + `git reset --hard FETCH_HEAD`
  原地刷新（快路径零网络 clone），缺失/损坏才全量 clone（先克隆到
  `clone-<hash>.tmp` 再原子 rename，崩溃不留半valid `.git`）；
- **`from_git` 重写为 `refresh_shallow_clone` + `from_path`**：
  克隆根即缓存根，`from_path` 的 warm/增量管线原样生效——含
  [content-hash-dirty-check](../bug-fix/2026-09-01-content-hash-dirty-check.md)
  的内容哈希兜底，re-clone 的 mtime 全变被吸收为 no-op verify；
  真内容变化只 re-encode 变化文件。`root: Some(clone_dir)` 使
  `refresh_incremental`、MCP `RepoStamp`（mtime 脏检查）、
  后续 `read_snippet_context` 全部可用；
- **clone 生命周期**：`.live` 标记（`mark_clone_live`，每次 warm/
  refresh touch）；`cleanup_orphan_clones` 挂入现有 orphan sweep，
  回收没有 live 标记的 clone 目录——索引缓存被清理后 clone 不残留；
- **CLI 修复**：`build_index_scoped` 的 `validate_root` 用
  `is_git_url` 短路，git URL 交给 `from_git`（对本地路径的
  fail-fast 语义不变）；
- **删除**：`compute_file_sizes`（唯一调用方是旧 `from_git`）与
  `main.rs` 的 `std::process::Command` import。

ref 语义：首版不做 `git fetch` 后 ref 存在性校验的细分（force-push、
分支删除都落在 fetch/reset 的 git 错误里，报错信息含 git stderr）。

## Alternatives considered

- **不缓存 git 索引，只优化冷构建** — 冷构建 20s 里 tree-sitter
  解析占大头，优化空间小且不解决重复 clone 网络成本。
- **缓存 clone 目录但每次全量重建索引** — 只省 clone 一半。
- **只 `git fetch` 不重 clone** — 已采纳为快路径；慢路径（无 clone）
  仍全量 clone。ref 移动/删除的复杂语义由 git 自身报错兜底。
- **example 的 `std::mem::forget(tmp)` 泄漏临时目录** — 长期运行
  的 MCP 进程积累孤儿；本实现固定路径 + live 标记 + orphan sweep。
- **`url@ref` 键含 commit id** — 每次上游推进都是新键，失去
  跨 commit 的增量复用；键停在 ref 粒度，内容变化由增量刷新处理。

## Consequences

- 收益（本地 file:// 双仓库实测）：第 2 次查询起
  `disk_cache_hit=1` warm 命中，不重做网络 clone；上游推进一个
  commit → `incremental_refresh modified=1 reused_rows=1`（1ms 级），
  新函数可检索；force-push 重写全部内容 → 增量管线退化为逐文件
  刷新，不崩溃不重 clone。
- 代价：clone 目录与索引缓存双份磁盘占用（`.live` 标记 + orphan
  sweep 治理孤儿）；首版 clone 刷新是 fetch+reset，比裸 clone 多
  一次本地 git 调用（ms 级）。
- 边界：并发同 URL 首次冷 clone 靠 `.tmp` + rename 原子性兜底；
  极端并发下后完成者覆盖先完成者，内容仍一致（同一 ref）。

## Testing

- 单测 2 个（`index::cache::tests`）：orphan clone 无 live 标记被
  回收、live 存活；`git_source_key` 区分 url/ref。`cargo test --lib`
  166 全过（上次 164 + 新增 2）。
- 端到端（本地 bare 远端 + file:// URL，`SEMBLE_RS_TIMING=1`）：
  冷建 `disk_cache_hit=0` → 二次 `cache_present=true stamps_differ=
  false` + `disk_cache_hit=1`；上游加函数 →
  `incremental_refresh removed=0 modified=1 added=0 reused_rows=1`，
  新函数 gamma 可检索；force-push 全量改写 → 增量刷新正常完成且
  新内容可检索；删缓存条目 + 去 live 标记 → sweep 回收 clone。
- 本地路径回归：`from_path` warm/增量行为不变（seed 目录
  `disk_cache_hit=1`）。
- 质量门：regression121 hit1=0.9008 / hit5=1.0000 / MRR=0.9421 /
  ndcg5=0.9371，与基线一致（同上次，源码自身演进带来的微升）。
- 输出对拍：3 仓库 × 3 查询 × `-k 10 --json`，HEAD 二进制 vs 新
  二进制排序/路径/行号 **0 差异**；3 处分数尾数 ±1e-6 漂移经
  HEAD 双编译复现，属 LLVM 向量化跨会话非确定性，与改动无关。
