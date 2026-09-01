# Agent Note: criterion 性能基准套件（性能回归门）

Status: implemented

## Problem

质量有 regression121 门禁（hit1/hit5 不得回退），**性能没有任何回归门**。
README 与 note 里引用的性能数字——streaming BM25 构建、mmap warm load、
增量刷新、查询亚毫秒——全部依赖手工验证。已有教训：query-phase-perf-p0
记录过 `f32_vec_from_le_bytes` 逐字节循环曾是 warm 启动 profile 第一
热点，这类劣化若有 bench 基线，引入当天即可发现。

## Decision

criterion 0.5 进 dev-dependencies，三套基准落位 `benches/`：

```text
benches/
  common/mod.rs        # mock 语料生成器（TempDir，70% rs / 20% py / 10% md，
                       #   子目录递归，确定性 xorshift PRNG，±30% 行数波动）
  bench_indexing.rs    # 冷 from_path（small/medium）、build_streaming BM25、
                       #   tree-sitter chunking（100/500/2000 行）、batch embed
  bench_warm_load.rs   # warm cache hit、增量刷新 touch_1/10/100、
                       #   touch 噪声吸收（本项目特有面）
  bench_search.rs      # hybrid 全链（5 查询）、topk 5→50 sweep、digest fixture
```

关键设计：

- **产物只写 TempDir**——仓库内任何被索引文件变化都会污染 stamp 并
  触发增量刷新（parity t1/t2/t3 事故的教训）；
- **`assert_corpus_indexable`**：语料经全管线索引 chunk=0 时 fail loudly，
  防止生成器与 walker 漂移；
- **bench_warm_load 是本项目特有面**（example 没有）：直接度量
  content-hash 吸收、bincode+CSR 并行加载、增量刷新管线的性能主张；
- **touch_1/10/100 分档**：内容真改（非 touch 噪声），量的是真实
  refresh 成本随变更规模的变化；
- digest fixture 基准把构建输出压缩管道也纳入回归面。

门禁形态（两档）：本地 `cargo bench` 为参考门（criterion 自动对比
上次基线，>10% 标红）；CI 档不接（共享 runner 噪声会让门禁狼来了），
性能敏感改动的提交说明引用数字。与 regression121 的关系：**121 是
必过门（质量），bench 是参考门（性能）**。

## Alternatives considered

- **手写 Instant 计时（encode_bench 风格）** — 无统计、无基线对比；
  criterion 三者都给且 dev-dependency 不进发布二进制。
- **divan** — API 新但生态/报告成熟度不及 criterion。
- **只做一次性 profile** — 回答"哪里慢"不回答"是否变慢"，互补非替代。
- **CI 立即接入** — 共享 runner 噪声；先本地基线积累再决定。

## Consequences

- 收益：性能敏感改动有本地回归门；README 数字有了可复现的自动化
  护栏；topk sweep / warm load / touch noise 三组数字互相印证前几轮
  优化的效果（见 Testing）。
- 首版实测（medium 语料，300 文件）：warm cache hit 47ms，
  incremental touch_1 47ms，touch_noise 全仓库 mtime 伪脏 46ms——
  **touch 噪声与 warm 同量级直接验证 #1 内容哈希吸收生效**（修复前
  这里是秒级全量刷新）；topk 5→50 仅 1.89→2.39ms（+0.5ms / 10×k，
  rerank tail 平缓）。
- 代价：dev-dependency 编译时间 +1-2 分钟（`cargo bench` 首次）；
  bench 与 lib test 共享 release profile。
- 边界：mock 语料不能代表真实语法树分布，bench 数字只用于**自己比
  自己**的回归检测，README 绝对性能主张仍以真实仓库实测为准；
  `from_path` 每 iter 冷建在大语料上较慢，LARGE 档暂不进 bench
  （Acceptance criteria 的 10 分钟上限守门，避免日常跑不动）。

## Testing

- `cargo bench --no-run`：3 个 bench 目标全部编译通过。
- `cargo bench --bench <each> -- --test`：三套 smoke 全部 Success
  （criterion 的 1-iteration 验证模式，覆盖 mock 语料全管线）。
- 真实采样：`search/topk_sweep`（100 samples）与 `warm/load` +
  `warm/touch_noise`（3s measurement）产出稳定分布（无异常离群）。
- mock 语料经全管线：bench_indexing 的 full_build 每次 iter 断言
  chunk > 0（`assert_corpus_indexable`）。
- README Benchmarks 节新增 criterion 运行说明与套件覆盖表。
