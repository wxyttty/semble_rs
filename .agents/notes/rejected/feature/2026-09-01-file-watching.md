# Agent Note: file watching（推送式索引失效）——评估后暂缓

Status: rejected — stamp 节流（2s 窗口）已覆盖绝大部分收益场景，notify 依赖与平台差异的成本高于剩余收益；保留评估结论供未来重估

## Problem

MCP 长会话中索引新鲜度靠 `RepoStamp::is_current()` 拉式校验（每次
工具调用 stat 全部索引文件）。openclaw 级仓库 16k 文件 = 每查询
~3.3 万次 stat。file watching（notify crate，FSEvents/inotify）可
推送式失效，把 stat 成本降到零。

## Proposal

先落地 stamp 节流（[stamp-check-throttle](../feature/2026-09-01-stamp-check-throttle.md)，
已实现），file watching 留作重估方向：

- watcher 线程监听 repo 树，事件去抖（500ms）后标记 entry stale；
- 下一次工具调用触发正常增量刷新（复用现有管线）；
- notify 0.8+ 抽象了 FSEvents/inotify/ReadDirectoryChangesW。

## Alternatives considered

### Why not 立即实施 notify？
- **节流已拿走大头**：2s 窗口内 stat 全免，窗口外每次校验 ~25ms
  （17k 文件并行 stat 实测，cache.rs 注释）。MCP 会话查询间隔通常
  >2s，剩余浪费是每次 ~25ms——推送式把它降到 ~0，但绝对量已很小。
- **正确性风险不对称**：watcher 漏事件（macOS FSEvents 有已知
  边界情况：NFS、休眠恢复、大量快速写入）导致 agent 拿到旧索引
  且无自愈路径；拉式 stat 是"慢但确定"的语义。需要 fallback
  周期校验兜底，复杂度进一步上升。
- **依赖与平台差异**：notify + 跨平台事件语义统一是持续维护面；
  本项目当前零异步依赖的架构（手写 stdio JSON-RPC）会因此破例。
- **触发场景低频**：查询间隔 >2s 的会话里，stat 成本已被节流
  摊薄到不可感知。

### 什么时候重估？
- agent 出现"编辑后立即查询且 2s 窗口内"的真实工作流（如连续
  保存驱动型 agent loop）；
- 或 MCP 会话 profile 显示 stamp 校验（窗口外部分）重新成为
  热点（超大仓库 × 高频调用）。

## Consequences

- 不实施。stale 检查维持节流拉式语义；notify 不进依赖。
- 评估结论留痕：若未来重估，直接从"漏事件无自愈"这一正确性
  论证开始，而不是重新推导。

## Testing

无（未实施）。节流的收益验证见
[stamp-check-throttle](../feature/2026-09-01-stamp-check-throttle.md)。
