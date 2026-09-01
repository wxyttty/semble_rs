# Agent Note: 脏文件判定的内容哈希兜底（mtime 伪脏消除）

Status: implemented

## Problem

增量刷新的脏文件判定只比较 `(size, mtime)`（`create.rs::diff_file_stamps`）。
三类常见操作会造成 mtime 伪脏——文件时间戳变了但内容没变：

1. `git checkout` / 分支切换 / `git stash pop`：全仓库 mtime 刷新；
2. `touch` 或 rsync/tar 解包：纯时间戳变化；
3. IDE 保存未修改内容（重写同内容字节）。

伪脏的直接代价：diff 出"全部文件 modified"，触发全量 re-chunk +
re-encode + BM25 CSR 重建 + 三份 sidecar 重写。24 万 chunk 仓库上
这就是一次完整冷构建（~20s+），而实际上零字节变化。agent 工作流里
分支切换是高频操作，不是边角案例。

实现前还有一个矛盾信号：`create.rs::content_hash`（DefaultHasher）
是**无调用方的死代码**，且 SipHash 不适合内容指纹场景。

## Decision

`FileStamp` 携带 128 位 blake3 内容哈希，metadata 判脏后、进入
重解析前做一次内容校验，伪脏降级为 clean：

- **`FileStamp.content_hash: Option<[u8; 16]>`**（`serde(default)`）：
  128 位 blake3 截断（`cache.rs::content_hash_128`），不用 hex 字符串
  （省 4 倍空间），不用完整 32 字节（变更判定足够）；
- **冷建即哈希**（`source_stamp`）：冷构建本来就读全部文件做 chunk，
  顺手并行 blake3，换取后续所有增量检查的 touch 免疫；
- **`cache.rs::verify_dirty_by_content(root, old, &mut diff)`**：
  并行读 + 哈希 `diff.modified` 集合（clean 文件零 I/O），哈希相同
  → 从 modified 剔除；旧 stamp 无哈希（pre-v12 遗留）→ 计算并
  回填（该文件本轮保持 dirty，下一轮起免疫）；文件不可读 → 保持
  dirty 交给刷新路径处理；
- **两个接入点**：`from_path` 的增量分支（吸收全部噪声时持久化
  新 stamps 并保持 `disk_cache_hit=1`，timing 行
  `content_verify_absorbed_all_mtime_noise`）与
  `refresh_incremental`（无噪声时写回新 stamps 并返回 `Ok(0)`）；
- **CACHE_VERSION 11 → 12**：旧缓存整体失效一次，重建时补齐哈希；
- **删除死代码** `create.rs::content_hash`（DefaultHasher 版）。

依赖方（git-url-persistent-cache note）现在可以在 re-clone 的
mtime 全变场景下依赖内容校验保持增量复用。

## Alternatives considered

- **不修，接受伪脏全量刷新** — agent 分支切换后等 20s+ 换来与
  刷新前完全相同的索引，纯浪费。
- **复用 DefaultHasher（原死代码）** — SipHash 慢且语义不适合
  内容指纹；已删除，不留两套哈希。
- **example 的全量重哈希**（每次 walk 对所有文件算哈希）— 干净
  仓库也付常态成本；本实现只在 metadata 判脏后才读盘，常态零成本。
- **存完整 32 字节 blake3** — FileStamp 按 文件数 线性进入 payload，
  128 位截断对变更判定足够。
- **mtime + size + inode 三元组** — 不解决 checkout 场景（checkout
  连 inode 一起改），跨平台 inode 不可靠。

## Consequences

- 收益：touch/checkout/rsync 的 mtime 全变从"全量增量刷新"降为
  一次并行读 + 哈希（实测 17k 文件 ~25-50ms 量级，单文件仓库
  0ms）；伪脏场景完全不再触碰 chunk/encode/BM25 管线。
- 代价：冷构建多一遍顺序哈希（parse 主导的构建上占比 <5%）；
  pre-v12 缓存升级后第一次刷新对 metadata-dirty 文件多一轮哈希
  回填（一次性）；blake3 新增依赖（纯 Rust，无 transitive 惊喜）。
- 边界：`diff.modified` 集合极大且内容真全变时（force-push 后
  re-clone），校验层是纯开销——但这类场景本来就要全量刷新，
  开销占比小。

## Testing

- 单测 4 个（`index::cache::tests`）：touch-only 降级为 clean、
  真内容变化保持 dirty、legacy 无哈希 stamp 回填后下一轮免疫、
  FileStamp（含哈希）bincode 往返一致；`cargo test --lib`
  164 全过（基线 160 + 新增 4）。
- 端到端（临时仓库 + `SEMBLE_RS_TIMING=1`）：touch 全部文件 →
  `content_verify_absorbed_all_mtime_noise=0ms` 且
  `disk_cache_hit=1`（改前此处触发 `incremental_refresh`）；
  真改内容 → `incremental_refresh=1ms modified=1` 正常走刷新；
  `refresh` 子命令对 touch 噪声返回 "index already up to date"。
- 质量门：regression121 全量 hit1=0.9008 / hit5=1.0000 /
  MRR=0.9421 / ndcg5=0.9371（基线 0.9008/1.0000/0.9397/0.9337，
  MRR 与 ndcg5 微升来自本仓库源码自身演进，引擎路径未变）。
- 输出对拍：6 个基准仓库 × 10 查询 × `-k 10 --json` 全分数，
  HEAD worktree 二进制 vs 新二进制 **0 差异**（60/60 查询逐字节
  一致）；检索路径未触碰，符合预期。
