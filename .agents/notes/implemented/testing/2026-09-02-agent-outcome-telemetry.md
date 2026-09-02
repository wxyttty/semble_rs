# Agent Note: 从 agent 真实检索链推断"结局"标注，构建可回归的测试集

Status: implemented

## Problem

用户要的遥测不是 token 账（`stats.rs` → `~/.semble/savings.jsonl`，只有
call/results/snippet_chars/file_chars），而是 **query + 返回结果 + agent 对
这次返回的评价**——四类结局：resolved（直接够价值）/ partial（部分、还要查）/
helped_localize（缩小定位、减少追查）/ no_value（没用）。价值：同一份数据既是
真实素材又是实际测试集，直接回答"某检索器是否减少 agent 追问轮数"——这是
OCE-vs-semble 之争的真实判决数据源，比 CoIR/BRIGHT 合成集更贴近 agent 用法。

现状澄清（已核实）：`telemetry.rs` → `.semble/telemetry.jsonl` **本就**逐条记
`session/query/results[]/record_id`。缺的是：(a) 结局无结构化字段、
(b) 采纳无信号源、(c) 无消费脚本、(d) 写路径有并发损坏 bug（见 Consequences）。

## Decision

纯行为推断，不改检索排序、不改 MCP 协议。落地四件：

1. **采纳 proxy 写成"后续动作事件"（`telemetry.rs::record_touch`）**：
   `record_search` 写当下无法预知未来采纳，故采纳是**前向事件**——非 search
   工具（navigate/find_related/deps/impact）被调用时 append 一条
   `{"kind":"touch", tool, anchor, files[]}`，分析器回溯 join
   `touch.files/anchor ∩ 前序 search.top_files` 判采纳。`anchor`（agent 显式
   给出的 file_path/symbol）是最强信号：它直接点名了某个前序结果文件。
   这 4 个工具此前**完全不写 telemetry**，补上后 agent 的"拿到结果后做什么"才可见。
2. **分析器 `scripts/eval/telemetry_sessions.py`**：按 session 分组、ts 排序、
   按 repo 变更/时间 gap 切"意图链"，逐 search 推断
   `outcome ∈ {resolved, partial, helped_localize, no_value, session_end}` +
   `turns_to_resolve` + 首轮是否命中；`feedback`(4-5/2-3/0-1) 作弱监督覆盖推断。
   默认只分析 `source=mcp`（过滤 `cli-bench` 自测噪声），`--selftest` 用合成链
   验证 4 类判定。
3. **CLI 噪声隔离**：`main.rs` 的 `record_search("cli"→"cli-bench")`，与真实
   agent 的 `source=mcp` 分流。
4. **采集使能**：`mcp.rs` session id 优先取 pi 的 `PI_SESSION_FILE`（本会话实测
   存在）派生 `pi-<stem>`，一次 pi 会话 = 一条链、且 MCP 进程重启仍同 id；回落
   旧 `mcp-<pid>-<ts>`。**不改写路径**（分析器不依赖它，但 session 是链的 join key）。

同时修 **`append_json` 并发原子性**：原 `serde_json::to_writer`（内部多次小写）
+ 单独 `write_all(b"\n")` 跨进程非原子 → 并发 append 逐字符交错损坏。改为
序列化到单个 `Vec<u8>` 再一次性 `write_all`。分析器另加 `isinstance(dict)` 容错。

## Alternatives considered

- **显式 tool_result 捕获**（pi 侧 hook 拿真 read 采纳）：信号最准，但要改 MCP
  协议/pi 扩展；用户选**纯行为推断**，本轮不做。
- **靠 agent 主动调 feedback**：现状 85387 search 只有 1 条 feedback——不能把
  测试集建立在"agent 自觉"上；feedback 只做弱监督。
- **在 stats.rs 扩字段**：那是 token 账、无 query/session，语义不同；统一以
  telemetry.rs 为唯一真源，savings 保持纯 token 统计。
- **改写历史 search 行补 adopted 字段**：写当下无未来信息，且回溯重写整文件
  风险高；前向 touch 事件 + 离线 join 等价且无锁。

## Consequences

- **诚实的证据边界**（写进脚本与笔记）：semblo 只看得见自己的调用，看不到
  read/grep。`partial`（细化链）、`helped_localize`（向被采纳文件收敛）、
  `resolved`（后续 touch 触及本搜索 top_file）可推断；**"搜完没再搜" 且全程
  无人触及 → 记 `session_end`（不武断判 no_value）**。no_value 仅在"紧接完全
  无关的新 query / 换 repo"时给。
- **并发损坏是真 bug、已修**：现有 `.semble/telemetry.jsonl` 87013 行里
  **1617 行（1.9%）损坏**（`{{""kindkind""::` 逐字符翻倍），源于多进程并发
  append——正是"多 session 同时写同一路径"的目标场景，不修采集就不可靠。
  修复后新数据单写原子；分析器对残留坏行 dict 容错跳过。
- **现状印证 cold-start 判断**：本次 mcp-only 分析到 2605 条 mcp search
  （本会话 agent 实时写入的），但 `resolved≈0`（1617 损坏 + 旧二进制无 touch
  事件）——**结局可观测性依赖 pi 用新二进制重启 MCP**；此后自然积累即出真实素材。
  session 现值多为 None（早于串联），少量 `mcp-<pid>`。
- 回归门：reg121 剥计时字段与 baseline **bit-identical**（hit1=0.9008/hit5=1.0）
  ——遥测确为旁路；198 单测全过（+2：record_touch 去重/anchor、append 仍合法 JSON）。
- 关闭方式不变：`SEMBLE_TELEMETRY=off`；路径 `SEMBLE_TELEMETRY_PATH` 单一持久文件。

## Testing

- `cargo test --lib`：198 全过，含 `touch_event_dedups_files_and_records_anchor`。
- `telemetry_sessions.py --selftest`：4 类合成链全 PASS
  （search+deps→resolved；细化+采纳→partial/resolved；无关换题→no_value；
  单搜无后续→session_end）。
- reg121 逐位不变：`results/telemetry_outcome.json` vs `baseline_pre_admission.json`。
- `cargo clippy`：0 error、无新 warning。
- 真实数据跑通：`python3 scripts/eval/telemetry_sessions.py` 出 outcome 分布
  （证明链路端到端可用；resolved 需新二进制重启 MCP 后才有量）。
