# Agent Note: 吸收 zvec-grep 的检索契约纪律（A coverage / B readiness / C freshness / D scope / E 体积上限 / G 评测协议 / H 多路查询）

Status: implemented

参考：https://zvec.org/zh/ 、https://github.com/zvec-ai/zvec-grep （Apache-2.0，Node 22+，
`zg` CLI + loopback HTTP MCP）。同类竞品，只有 search + managed-rg + index 管理，
没有 deps/impact/tree/digest/plan/telemetry。

## Problem

对比 zg 后发现七处**契约层面**的缺口，都不是"功能少"，而是"说了没说清"或"能力存在但没露出来"：

1. **覆盖率误导**。`search`/`navigate` 是 top-k 排序采样（每文件一个代表 chunk），
   但对外表述是"drop-in replacement for grep"、README 发给用户的接入片段直接写
   "Use `semble_rs` instead of `ls -R`, `grep`, `cat`"。agent 照做就会把
   "排进 top-k 没有" 当成 "仓库里没有"。zg 用一张 Route/Coverage 表把
   `ranked sample` 和 `exhaustive` 分开，且它的评测文档自己点名"永远用我别看 grep"
   会高估收益——正是我们踩的方向。
   - 佐证：`navigate` 尾部 `.take(top_k)`（默认 MCP top_k=10、CLI 20），
     即"which code CALLS it"也只返回 k 条；描述却写 "Use this INSTEAD OF grep"。
2. **状态没有脚本闸门**。`status` 已经算出 `stale = added+modified+removed`，
   但只能靠人读输出；CI/脚本没有 exit code 可依据。
3. **结果不声明新鲜度**。CLI 每次 `from_path` 同步校验 stamp，但 MCP 有
   `SEMBLE_STAMP_WINDOW_MS`（默认 2000ms）节流窗——窗内直接复用 warm entry，
   期间 agent 自己的编辑不进索引；git-URL 源 `RepoStamp = None`，服务生命周期内
   永不复查。这两种情况过去都表现为"看起来正常"。
4. **静默丢文件**。`MAX_FILE_BYTES = 1_000_000` 对所有类型一刀切且**无任何计数**：
   1.2 MB 的 CHANGELOG/设计文档不进索引，agent 只看到"没结果"。
5. **缩小范围只能重建索引**。`search` 没有 glob / 语言过滤；`--content code|docs|all`
   参与 cache key，换个目录范围就要重新构建。更糟：`search` 早就挂着
   `filter_languages` / `filter_paths` 两个参数，**四个调用点全传 None**，且
   `filter_paths` 是 `file_mapping` 全路径精确匹配、零命中退回"不加限制"。
6. **多问题要多次往返**。agent 常连问三个相关题（概念 + 标识符 + 行为），
   每次一跑 = 一次工具调用 + 一轮上下文；我们有隐藏的 `bench` 批量入口，
   但没有面向一次探索的多路查询。
7. **端到端评测没有方法论**。我们有 100-query 检索质量 + 延迟 + token 比，
   但没有“工具开/关”的 agent A/B 协议；这类测量一旦随便跑，结论不可复用。

## Decision

### A. coverage 表述（纯文档 + 工具描述）

- `Cargo.toml`：`A drop-in replacement for grep/cat/read/ls` →
  `A discovery layer over grep/cat/read/ls ...（ranked chunks; native rg still owns
  exhaustive audits）`。
- README：`## Search` 下新增 **Coverage: ranked sample, not exhaustive** 路由表；
  接入片段把 "instead of grep" 改成"找*什么实现了某功能*时替代 grep+cat"，并显式
  保留 rg 做穷举；MCP `search`/`navigate` 两条 description 各加一句采样上限。
- 不动 h2 主标语的营销语义，只在副标题限定 "for code discovery"。

### B. `status --check-ready`

`index_status` 返回 `Result<bool>`（**ready = 至少一个缓存索引存在且零漂移**，
多 scope/model 条目取"或"）。flag 在 `main.rs` 侧决定 `exit(1)`，
输出保持原样。JSON 从裸数组改为 `{root, ready, indexes:[{fresh,
skipped_oversized, skipped_max_bytes, ...}]}`——`status` 是本轮未提交新命令，
无外部消费者，形状可以定契约。

### C. freshness

`types.rs` 新增 `Freshness { Fresh, PossiblyStale, Unverified }`（as_str 词表与
zg 对齐：`fresh`/`possibly_stale`，第三种是我们自己的 unverified 语义）。

- `SembleIndex.freshness`：`source_stamp` 取不到 stamp → `Unverified`，否则 `Fresh`。
- MCP `index_with(.., force_fresh) -> (&SembleIndex, Freshness)`（原 `index()`
  退化成 `force_fresh=false` 的包装，避免 4 个调用点无谓改动）。判定顺序刻意把
  `unverifiable` 放在最前——git-URL 条目 `stamp=None` 时 `is_some_and` 恒 false，
  会被误判成"复查通过"。
- 新增 MCP 入参 `refresh: true` 越窗强制复查，让声明可被解决而不只是可被观察。
- 渲染：human 路径进 header 行；`--compact/--outline/--group/--json` 走 **stderr**，
  保住 stdout 逐字节稳定（`--json` 仍是纯数组，diff 型评测不受影响）。

### D. 查询期 scope（`--glob` / `--lang`，MCP `globs` / `langs`）

`SembleIndex::search` 原有 `filter_languages` / `filter_paths` 两个参数**从来没有人传过**
（rg 确认四个调用点全传 None），且 `filter_paths` 是 `file_mapping` 的**全路径精确匹配**、
零命中时 `get_selector` 返回 `None` = 不加任何限制——正好是“缩小范围反而搜到全部”的错。
所以本轮删掉 `get_selector`，换成 `src/scope.rs::QueryScope`（一个类型，一条语义）：

- 规则有序、**最后命中者生效**、`!` 前缀排除，与 `rg --glob` 同构（agent 可转移已有知识）；
- 无分隔符的 pattern 走 basename 语义：同时编译 `p` 与 `**/p` 两个 glob（globset 的
  `**` 不保证匹配零目录）；
- **一旦存在正向规则，默认翻成“排除”**——`-g '*.ts'` 必须真只搜 .ts（首轮实现漏了
  这点，两个单测直接抓出来）；
- 只有 `!` 规则时仍是全集减法，不是白名单（`negative_only_rules_keep_everything_else`）。

新依赖 `globset = "0.4"`：已在 `ignore` 的传递依赖树里（Cargo.lock + target 已编译），
不是拉新 crate；自写 `*`/`**`/`?` 匹配器易错且没有收益。**没有**用 `ignore::Gitignore`
复用它的规则引擎——`Gitignore::matched` 要求路径在构建 root 下，相对路径会退化成
`Match::None`，为省 40 行引入一个方向相反的约束不值。另外 glob 与 `-t/--type` 不同名：
我们内部词汇已是 `language`（`tree --lang`），沿用 `--lang` 保证自己的一致性优先于模仿 rg。

零命中区分：“scope 匹配 0 文件”与“没加 scope”必须可分，所以 `search()` 在 scoped
且空集时**直接返回空**（不退回无限制），footer 输出 `scope 2 glob(s): 23 files / 915 chunks`。

### H. 多 query group + `--fuse`（CLI `--also`，MCP `queries` / `fuse`）

目的不是少打字，是**减少 agent 往返**（一次调用带三个问题，共用一个 warm 索引）。

- 融合用 **RRF**而非原始分：每组分数只在自己的候选集内归一化，跨组不可比。
  `RRF_K` 从两处局部 `const` 收拢为一个 `pub(crate)` 定义（通道融合与组融合共用），
  避免两个 60 各自漂移。注：`rrf_merge` 在 HEAD 就已是无调用者的死代码（本轮只取出它的局部常量，
  未新增 `never used` 告警）。融合后分数重归一化到 (0,1]，打印数字的含义不变。
- **只按 chunk 位置去重，不做每文件一个代表**：多 query 的意图就是触及同一文件的第二段
  相关代码（MCP 本来已允许 2 chunk/文件）。`fuse_groups_keeps_distinct_chunks_of_one_file` 定住这点。
- 不 fuse 时每组自带 `--- group N ---` 头；**machine 模式（`--compact/--outline/--group/--json`）
  头走 stderr**，`--json` 多组时输出 **JSONL**（每行一个 `{query, results}`）——
  单组时维持裸数组契约不变。第一版把组头打到 stdout 直接弄坏了 JSONL 解析。
- MCP 多组非 fuse 时**只给 `groups`，不再重复一个顶层 `results`**（否则上下文翻倍），
  每组带自己的 `record_id`（保留每次查询的遥测数据集粒度）。
- **为何不用变长位置参数**（zg 是 positional）：clap 硬约束——变长 positional 后的
  `[PATH]` 必须 `last(true)` 或 `required`，而 `search "q" ./proj` 是全仓文档与用户习惯
  的写法。改为 `--also` 重复选项，向后完全兼容。

### G. `benchmarks/PROTOCOL.md`

把 zg 评测文档里可迁移的方法论具体化到**我们的** harness（`regression121`、
`scripts/eval/*.py`、`SEMBLE_TELEMETRY_PATH`）：配对 A/B、四指标（judge↑/tokens↓/calls↓/wall↓，
**索引准备时间单列**）、六条 pitfall（新增第 6 条：行为变更后必须重建，否则测的是
上一个 commit 的缓存）。其中两条直接约束了本轮 A 项：“别写‘永远用我别看 grep’”
本身就是测量偏差；“先 smoke test 工具可调用性”给出了首次失败 → 整轮弃用工具的具体失效模式。
README Benchmarks 开头链过去，否则没人会看到。

### E. 类型感知体积上限 + 覆盖率声明

`file_walker::max_bytes_for_path`：Markdown **8 MiB**，其余（代码 + 结构化配置）
保持 **1 MiB**。判据用 `language_for_path(path) == Some("markdown")`，不复制扩展名
清单（同文件已有"penalty drift"教训注释）。

- **不照抄 zg 的 256 MiB 文本上限**：我们的 BM25/嵌入构建代价与字节数线性相关，
  抬高到 256 MiB 会把 lockfile 级产物灌进索引；`.yaml/.toml/.json` 留在 1 MiB
  正是为此。zg 的场景是"整本书都能搜"，我们是代码检索。
- **不新增 `FileCategory::Data`**：Document 只有 {.md,.yaml,.yml,.toml,.json}
  五个条目，为区分 prose/structured 而动 category 枚举会波及 `--content docs`
  语义与 penalties 判定，收益不成比例。改为 prose 单点抬升。
- 顺带补 `pnpm-lock.yaml` 进 `LOCKFILE_NAMES`（`.yaml` 在 allowlist 内，是唯一
  还需要按名拦截的 lock 文件；`yarn.lock`/`Cargo.lock`/`uv.lock` 扩展名本就不过）。
- `CACHE_VERSION` 14 → 15：抬上限后 **stamp 文件集合不变**，v14 载荷会继续以
  "fresh" 自居却从未读过那些 Markdown——属于自我声明失信，必须重建而非将就。
- 覆盖率数字来自 stamps（每个被 walker 放行的文件都有 stamp，含被拒的），
  `skipped_from_stamps` 一趟 O(files) 无 IO；做成 `SembleIndex::skipped_files()`
  **懒算**，只有渲染 header 时才付这一趟，避免给 warm 查询加固定开销。

## Alternatives considered

- **加 `--rg` 穷举模式**（zg 有 managed ripgrep）：本轮不做。仓库里已有
  `find-pattern`(ast-grep) 与宿主自带 rg，双实现维护成本大于收益；先用文案与
  工具描述把路由交回 agent。
- **H 用原始分融合**：跨 query 不可比，会错排。改用 RRF。
- **H 用变长 positional query**：会被 clap 逼着把 `path` 改成 `last(true)`，破坏既有 CLI 用法。
- **D 复用 `ignore::Gitignore` 的规则引擎**：相对路径与 root 的约束方向不对，不自写只多几个坑。
- **把 freshness 放进 `--json` 对象里**：会破坏 stdout 数组契约，改走 stderr。

## Testing

`cargo test --lib` 212 passed（本轮新增 12 例：scope 7 例、`fuse_groups` 3 例、
prose size 1 例、coverage gap 1 例 + 扩写 1 例）。

手工端到端（/tmp 沙箱 + 独立 `SEMBLE_RS_CACHE_LOCATION`，含 1.2 MB big.md 与
2.6 MB huge.rs）：

| 场景 | 结果 |
| --- | --- |
| 无缓存 `status --check-ready` | `no index cache found` + **exit 1** |
| 建索引后 `status` / `--check-ready` | `✓ fresh skipped=1` + exit 0 |
| 追加一行后 | 无 flag exit 0、带 flag exit 1；`--json` `ready=false fresh=false` |
| 1.2 MB Markdown | 现可命中 `docs/big.md:27982-28003`（旧版静默丢弃） |
| 2.6 MB `.rs` 里的独有 token | 返回无关文件 + `index: fresh; 1 file(s) over size cap not indexed (largest 2636 KB)` |
| `--compact` / `--json` | stdout 无附加行，trust 行进 stderr；`--json` 仍是纯数组 |
| MCP 三连（建索引→改文件→窗内查） | `fresh` → `possibly_stale` → `refresh:true` 回到 `fresh` |
| MCP `skipped` 字段 | `{'count': 1, 'max_bytes': 2700021}` |
| D：`--glob 'src/**' --glob '!src/ranking/**'` | footer `scope 2 glob(s): 23 files / 915 chunks`，首条不再来自 src/ranking |
| D：`--glob 'nowhere/**'` | `No results found.` + `scope ...: 0 files / 0 chunks`（不回退成无限制） |
| D：非法 glob | `error: invalid glob: src/[.ts` + **exit 2** |
| H：`--also` 两组 | 各自 `--- group N ---` 头，单组行为逐字节不变 |
| H：`--fuse` | 两组共有的 chunk 升到首位且得 1.000 |
| H：`--json` 多组 / 单组 | 多组 = 可逐行解析的 JSONL；单组 = 纯数组（不变） |
| H：MCP `fuse` / 多组 | `results`+`queries` / `groups[]` 各自带 `record_id`，无顶层重复 results |

## Consequences

- 所有存量缓存作废一次（v15），首次查询付一次全量重建。
- 对外表述从"替代 grep"收敛为"替代发现型 grep + cat"。这是**主动收窄承诺**，
  换取 agent 不把排序采样误当穷举结论。
- `status --json` 形状变化（数组 → 对象）。
- `SembleIndex::search` 签名从 `(query, top_k, alpha, filter_languages, filter_paths)`
  改为 `(query, top_k, alpha, scope)`——旧参数无人使用，不算 breaking change；
  但这是 pub API，下游若自己调过需同步。
- 新增直接依赖 `globset`（本在 `ignore` 传递树内，不增二进制依赖风险）。
- 多组 `--json` 输出为 JSONL，与单组裸数组不同——已在 README 写明。

## 未吸收清单（zg 有、我们判定不要）

| 项 | 不要的理由 |
| --- | --- |
| HNSW/IVF/DiskANN/RaBitQ/INT4/WAL/多进程并发读 | 服务"十亿级向量 + 边缘设备"；我们 22–1600 文件本地仓 + 静态 embedder，Flat 扫描够用 |
| PDF/PPT/图像多模态、iOS/Android、Zvec Studio GUI | 超出 code-search agent 边界，对方自己也只放 roadmap |
| loopback HTTP daemon + Bearer token | stdio MCP 无端口无凭据面；对方也承认默认无 token |
| 远程 embedding + elicitation 授权流 | 与 README "no daemon, no API keys, no GPU" 定位正面冲突 |

## 下一轮候选（尚未做）

1. `install/uninstall --target` + `BEGIN/END` marker 托管接入块
2. `--explain`（排序信号逐项打分，debug 用）
3. 符号级 scope（`symbolTypes` / `preferSymbol`）、`modifiedAfter/Before` 时间过滤
4. agent 端到端 A/B 实跑（按 PROTOCOL.md，先 10% 抽样）
