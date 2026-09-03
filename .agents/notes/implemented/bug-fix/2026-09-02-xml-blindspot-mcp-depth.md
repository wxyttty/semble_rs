# Agent Note: XML 索引盲区修复 + MCP 深度模式（真实 agent 会话驱动的两项修复）

Status: implemented

## Problem

真实 pi agent 会话（jcfx，Java+Vue+MyBatis 大仓）暴露两个实测问题：

1. **XML 索引盲区**：`file_walker` 扩展白名单无 `.xml` → 42 个 MyBatis
   mapper XML（业务 SQL + 中文注释所在）完全不进索引。实测后果：
   - Q2 `mirror_flag` 漏 `SendListMapper.xml` 两处 SQL 过滤，agent 自评
     5→3 并下判"精确标识符查询下 grep 才是最优工具"；
   - Q3 件数口径（`SUM(proxy_package_qty)`/邮包 CASE）最后靠 `rg` 补齐。
   多出的检索轮数大半在补这块盲区。
2. **MCP 返回形态是"指针"不是"装配"**：`search` 默认 top_k=5 且每文件
   硬性 1 块（`rerank_topk` 去重），一次 ~5 指针；而 Q3 答案横跨
   ServiceImpl+DO+Mapper SQL+前端 Form 五类文件 → agent 被迫多轮 search
   拼图（实测 6 次）。同题 OCE warm 后 3 次检索 + 1 次 grep = 4 调用
   完成（其单次返回 20-44k 覆盖装配块）。

## Decision

- **A. 白名单加 `.xml`**（`file_walker.rs`，category=Code，language="xml"）：
  无 tree-sitter 语法 → 走既有行级 fallback 切块，BM25 直接命中 SQL/中文
  注释；`graph.add_file` 对未知语言静默跳过，无 panic 路径。
  连带把 **`target` 加入默认忽略目录**：Java 仓 `target/classes/**.xml`
  会让每个 mapper 以 src+build 双份入索引。
- **B. MCP 深度模式**（`mcp.rs` search 分支）：`top_k` 默认 5→10，并在该
  调用内设 `SEMBLE_COVERAGE_MAX_PER_FILE=2`（聚合二次注入 + rerank 回填
  两处都读此 env），调用后立即恢复——CLI/benchmark 路径不受影响，回归
  门禁逐位不变。每次 search 返回 ~10 条、含每文件第二个非重叠块
  （行区间不重叠，`SEMBLE_COVERAGE_OVERLAP=0.6` 抑制）。
- **context_lines 深度默认**（mcp.rs）：MCP search 的 context_lines
  默认 0→6。动机：OCE 的 formatted_retrieval 附全函数体（agent 拿到即用，
  无需二次 read），semblo chunk 是裁剪窗口——jcfx Q3 会话里 agent 为看
  调用上下文额外做了 2 次 read。6 行上下文使 chunk 自包含可判定，
  payload 增幅 ~30%（实测 6 结果 ≈2.4k tok）。工具描述同步更新（默认 6，
  传 0 关闭）。
- 查询语言指令修正（同批证据）：`search` description 与 server instructions
  废止"一律英文"，改为**匹配仓库自身词汇**：标识符逐字保留；zh-commented
  仓库必须带原域词（发运单/件数/三明代发——BM25 精确命中注释，实测优于
  意译）；**明确禁止泛化英文词**（save/validation/package 实测拉进
  ValidationUtils/TenantPackageController 等，rating 1）；泛化英文仅对
  纯概念题的语义通道有补充价值，且原词在前。

## 证据边界（诚实记录）

- **"结构工具没人用"的真正根因是暴露 bug**：`navigate` 在 `call_tool` 有
  实现，但 `tool_definitions()` 漏声明 → 对所有 agent 隐藏。修复并 E2E
  验证（tools/list 含 navigate）后，同题重测：**`semble_navigate ×4`
  （references proxyPackageQty/getProxyPackageQty/ProxyPackageQty +
  definition setProxyPackageQty）、grep 族 0、digest 0**——"agent 不用
  结构工具"是暴露 bug，不是 agent 偏好。
- **navigate 给了 grep 给不了的证据形态**：agent 最终答案里写
  "navigate(references) 确认 getProxyPackageQty 仅 2 处调用""find_related
  未发现生成点，据此判断为 SQL/外部数据带入"——完备性断言，grep 不天然
  提供。且 `navigate(setProxyPackageQty)` 一发命中 DemoBookServiceImpl:297
  （此前 semble/OCE 均未直接给出、靠 grep 才拿到）。
- **但仍要承认**：同题 OCE warm 后 4 调用（3 检索+1 grep）vs semble 修复后
  19 调用；注入 token 23k(OCE) vs 28k(semblo)——**调用数 OCE 仍少**，因为
  其单次返回覆盖装配大块（32k 预算）而 semble 是 top-k 指针。深度模式
  收窄了差距（59k→28k token、grep 清零）但没有反超。semblo 的稳态优势
  收敛为：零配置、本地毫秒、无 API、navigate 事实 + XML 覆盖补齐；
  OCE 的优势是少调用大装配，代价是 14-47s/查询 + API + 先 sync。
- 样本 n=1（单题单仓），非统计结论。

## Alternatives considered

- **换强嵌入模型**：对"XML 盲区"无效（文件不在索引里），对纯概念题有
  独立贡献但引入模型依赖；后置。
- **LLM rerank**：候选内精度，不解决召回洞与返回形态；违背零依赖定位。
- **MCP 深度模式默认对 CLI 也开**：reg121 显示短查询 backfill 有代价
  （hit5 -0.008），CLI/基准保持 1；仅 MCP（agent 读 snippet 即载荷）
  默认 2。
- **把 coverage backfill 默认全开**：同上，等 MCP 路径的真实 session
  数据再定。

## Consequences

- **A 验证**：jcfx 上 `SUM(CASE WHEN package_qty`（mapper XML 专有字面量）
  首位命中 `CarryDtMapper.xml:37`；`mirror_flag SendListMapper` 返回
  `SendListMapper.xml`（修复前该文件不可见）。`target/` 加入默认忽略后
  build 副本不再重复入索引。
- **B 验证**：同查询 MCP 路径 `max_per_file=2`（9 unique/10 results，
  `ProxySendCreateForm.vue` 177-204 + 1-13 两个非重叠块）；CLI env=1 与
  env=2 对照均按设计。
- **回归门**：198 单测全过；reg121 剥计时字段与 baseline **bit-identical**
  （hit1=0.9008/hit5=1.0）——6 个基准仓无 .xml 语料，索引范围变化未影响
  排序；clippy 0 error。
- **telemetry 联动**：MCP 深度模式的第二次 search（同文件第二块）会经
  `record_touch` 产生采纳信号；本轮真实 session 已见 5 条 touch
  （navigate anchor=proxyPackageQty/setProxyPackageQty/...）。
- 需 pi 重启 semble MCP 加载新二进制后，Q3 类查询的重试轮数才反映上述修复。

## Testing

- `cargo test --lib` 198 全过；`cargo clippy` 0 error。
- E2E MCP stdio：tools/list 含 navigate；jcfx 真仓 navigate
  `references proxyPackageQty`=12、`references setProxyPackageQty`=1
  （DemoBookServiceImpl:297）。
- reg121：`results/xml_scope_plus_mcp_depth.json` 与
  `results/ignored_dirs_extended.json` 均与 baseline 逐位一致。

## OCE 吸收清单（本轮及后续）

逐项对照 OCE 源码后，**已吸收**：

- **忽略目录清单扩充**（file_walker.rs `default_ignored_dirs`）：从 OCE
  `source_filter.py::IGNORED_DIRECTORY_NAMES` 吸收 vendor/generated/
  coverage/bower_components/site-packages/.gradle/.idea/.vscode/.turbo/
  .nuxt/.output/.svelte-kit（全为非源码目录）；加上 target（Java 构建）。
  早期已吸收 NUL 二进制检查。reg121 逐位不变。
- **XML 索引**：OCE 侧 source_filter 不排除 .xml（黑名单制），是它
  SQL 层可召回的原因之一；semblo 白名单制已补齐。

**评估后不吸收**（附原因）：

- **LLM rerank / intent 分类 / query rewrite**：与 host agent（pi 本身是
  LLM）职能重叠，MCP 里重复收费；且真实会话证明 agent 会自己分解查询。
- **checkpoint/working-set 模型**：面向 HTTP 多客户端共享索引设计；
  semblo 本地单会话直接扫盘 + content-hash 增量，无此需求。
- **formatted_retrieval 大块装配（32k 预算）**：两种形态取舍——OCE
  少调用大装配，semblo 多调用小注入。本轮 MCP 深度模式已取其长
  （每文件 2 块）而不取其重（32k 预算）。
- **per-stage 阶段耗时入遥测**（RetrievalAudit.stages）：有价值但
  semblo 已有 SEMBLE_RS_TIMING stderr；入 jsonl 待真实数据需要时再加。
- **凭据热重载 / admin 面 / Redis 队列**：服务态专属，单体工具无意义。

## 已知边界（未修，附探针证据）

**zh 自然问句 vs "复述问句的注释文件"**：构造探针（OtherService.java
注释里逐字重复问句 30 遍 + 含答案的 mapper XML）下，问句原文文件
BM25 近满分（1.0），XML（注释含 三明代发件数/零头包 字面量）被
MIN_SCORE_RATIO=0.12 全局截断线滤出结果。根因：zh 查询的语义通道
（静态英文调优模型对 SQL/XML 内容弱）+ z-score 融合，压过部分重叠的
BM25 命中。修它需动融合归一化/截断策略，而 reg121 无 zh 基准可守门，
盲改风险大于收益。真实会话未见此形态（run8 最终答案已引用 mapper
XML），列为观察项；若后续真实 session 复现，再考虑
"BM25 通道 top-N 豁免全局截断"类修复。
