# Agent Note: MCP repo 参数可选化（隐式根解析 + 解析来源显式标注）

Status: implemented

## Problem

MCP `search` / `find_related` / `deps` / `impact` 的 inputSchema 都把
`repo` 列为 required。单仓库会话（绝大多数 agent 用法）里每次调用都
必须重复传同一个 repo 字符串——纯冗余 token，还留了错传路径的风险
（agent 把别的仓库路径填进来，得到意料之外的索引构建）。

## Decision

- **`mcp --path <dir>`**：serve_stdio 新增 default_path 参数，缺省取
  进程启动时的 cwd（**启动时捕获一次**，不是每请求取——避免 agent
  工作目录漂移引起缓存键漂移）；
- **`ServerState.default_root: String`**：四类工具（search /
  find_related / navigate / deps / impact）的 repo 提取统一改为
  `args.repo.unwrap_or(default_root)`（owned String，规避与
  `state.index(&mut)` 的借用冲突）；
- **schema 变更**：`repo` 从 required 移除，properties 保留并加
  description（"optional; omitting it searches the server's default
  path (--path or cwd)"）；
- **`repo_resolved` 显式标注**：五类工具响应 JSON 都携带
  `repo_resolved` 字段（实际使用的仓库路径）。隐式解析的危险在于
  "agent 不知道实际搜了哪"，显式说出来之后隐式就安全了；
- **initialize instructions**：追加一句引导
  "When your session targets one repository, start the server with
  --path and omit repo in tool calls; every response carries
  repo_resolved"；
- **fail-fast**：`--path` 指向不存在路径时首次工具调用由现有
  `validate_root`（`state.index` 内）拒绝，报错含路径。

## Alternatives considered

- **维持 required** — 零改动，但每次调用 ~20 token 冗余且错传风险在。
- **只回退 cwd，不加 `--path`** — GUI MCP client 的 cwd 常是 home，
  `--path` 给配置层一个确定锚点；成本仅是 serve_stdio 一个参数。
- **隐式解析但不标注来源** — 静默默认是 agent 事故温床（以为搜 A
  实际 cwd 已变）；example 把"resolved source is always surfaced"
  列为 0.3.0 特性，显式标注是精髓。
- **服务端预热默认仓库索引**（启动即构建）— 剥夺"首个调用可能不搜
  默认仓库"的惰性；留到有真实延迟反馈再考虑。

## Consequences

- 收益：单仓库会话每工具调用省 ~20 token，且不可能因错传 repo
  触发意外索引构建；`repo_resolved` 让隐式解析完全可审计。
- 兼容：老 client 继续显式传 repo 行为不变（显式值优先）；多传字段
  本来合法，仅享受不到新便利。响应新增 `repo_resolved` 字段是
  additive（现有 agent 解析不会破坏）。
- 代价：响应体积 +~40 字节/调用（换掉的是 ~20+ 字节的 repo 必传，
  净收益为正）。

## Testing

- 端到端（stdin/stdout JSON-RPC 驱动真实进程）：initialize 的
  instructions 含 --path 引导；tools/list 里 search 的 required 不含
  repo；不传 repo 的 search 返回 `repo_resolved` + 3 结果
  （top-1 src/utils.rs:1-31）；不传 repo 的 find_related 同样工作；
  显式传 repo 时行为一致；`--path /nonexistent` 时首次调用返回
  "path does not exist"（fail-fast 生效）。
- 回归门：regression121 hit1=0.9008 / hit5=1.0（与基线一致——
  本改动只动 MCP 壳层，检索路径未触碰）。
- `cargo test --lib` 178 全过。
