# Agent Note: MCP stale 检查节流（RepoStamp stat 风暴消除）

Status: implemented

## Problem

MCP 会话中每次工具调用触发 `state.index()`，其中 `RepoStamp::is_current()`
对索引内全部文件逐一 stat（size + mtime 两次 syscall）。openclaw 级仓库
（16k 文件）= 每次查询前 ~3.3 万次 stat——即使索引完全新鲜也要付。五个
查询的会话就是 16 万次 stat（80-500ms 会话级浪费）。

## Decision

`CacheEntry` 增加 `last_stamp_check: Option<Instant>`，`state.index()` 的
stale 判定加时间窗节流：

- 窗口默认 **2000ms**（`SEMBLE_STAMP_WINDOW_MS` 可配置，0 = 恢复逐次
  校验）；
- 窗口内直接信任上一次检查结果（跳过全部 stat）；窗口过期后走完整
  校验，发现 stale 仍走正常重建路径；
- Entry 命中缓存服务时刷新窗口标记（连续 warm 调用全部跳过）；
- 只影响 MCP 进程内行为——CLI 每次新进程，无窗口概念，路径零变化。

正确性：2s 窗口内的编辑不可见是唯一代价，但 agent"改文件→查询"的
实际间隔远大于 2s（编辑器保存 + agent 思考轮次）；即便命中，下一轮
调用（>2s）自动补上刷新。节流只推迟判定，不改变刷新逻辑。

## Alternatives considered

- **notify crate 文件监听** — 推送式失效最优雅，但新依赖 + 平台差异
  （FSEvents/inotify）+ 事件去抖；先验证节流收益再决定升级。
- **只 stat 目录 mtime** — 不反映文件内容修改，不可靠。
- **去掉 size 只查 mtime** — 削弱 checkout 场景的第二信号。
- **完全去掉 stale 检查** — 破坏"agent 编辑后索引更新"核心场景。

## Consequences

- 收益：MCP 长会话中每次 warm 查询省 ~3.3 万次 stat（openclaw 规模，
  80-500ms/会话量级的纯 syscall 浪费消失）。
- 代价：2s 窗口内的编辑不可见（可配置；语义已在文档说明）。
- CLI/parity/回归门路径零影响（CLI 无进程内复用）。

## Testing

- `cargo test --lib` 184 全过（182 + encode-cache 2；节流逻辑由
  MCP 端到端覆盖）。
- openclaw 端到端：连续查询 `build_index_total` 稳定 585-588ms，
  `q_semantic_scan` 4-5ms（无 stat 风暴引入的抖动）。
- 回归门：regression121 hit1=0.9008 / hit5=1.0（与基线一致）。
