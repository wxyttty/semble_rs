# Agent Note: 索引准入补漏（NUL 二进制检查 + 白名单内生成文件名过滤）

Status: implemented

## Problem

OCE（OpenContextEngine）项目的上传准入规则（`source_filter.py`）用 Git 同款
NUL 字节信号拒绝二进制文件，并维护 ~60 项生成文件后缀黑名单。对照 semble_rs
现状发现两个索引质量缺口：

1. **无 NUL 检查**：`index/create.rs::process_one_file` 只有
   `MAX_FILE_BYTES=1MB` 和 `read_to_string` 失败兜底。白名单扩展名（如
   `.json`）但实际是二进制内容的文件（如 `bun.lockb` 被误判、损坏文件）
   会被 `read_to_string` 以 UTF-8 lossy 方式读入并完整索引成噪声 chunk。
2. **白名单内 lock 文件漏网**：walker 是白名单扩展制，`.lock`/`.map`
   本就不在白名单（已被排除），但 `package-lock.json`、
   `npm-shrinkwrap.json` 以 `.json` 命中白名单 —— npm lock 文件动辄
   3-10 万行纯噪声，占索引体积与检索位。

## Alternatives considered

- **全量搬 OCE 60 项后缀黑名单** — 大部分（媒体/压缩/字体）已被
  白名单扩展制天然排除，照搬是死代码。只补相交缺口。
- **内容启发式判 lock（如长行比率）** — NUL 检查 + 文件名精确匹配
  已覆盖实际缺口，启发式引入误伤风险（紧凑 JSON 配置）。
- **在 chunking 层丢弃而非 walker 层** — walker 层拦截省掉整个文件的
  parse/embed 成本，且 cache stamp 语义不变。

## Testing

- 单测：NUL 文件跳过（不 panic、返回空 work）；`package-lock.json`
  被过滤、普通 `.json` 不受影响。
- regression121 门禁：hit1/hit5 不低于 baseline（0.9008/1.0000）。
  预期无变化（121 任务仓库无此类文件），此门禁只证明无回归。
- 对含 `package-lock.json` 的真实仓库验证索引体积下降。

## Decision

- `src/index/create.rs::process_one_file`：`read_to_string` 成功后
  `source.contains('\0')` → 返回空 `FileWork`（chunks/node 皆空，与
  oversize 路径同形态）。位置在 io_ms 计时之后，NUL 检查计入 IO 段。
- `src/file_walker.rs::is_likely_minified`：入口先比对
  `LOCKFILE_NAMES`（`package-lock.json` / `npm-shrinkwrap.json`，
  小写归一，大小写不敏感），命中即过滤；再走原 minified 模式匹配。
- 单测 3 个：`nul_byte_content_is_admitted_as_empty_work`、
  `plain_json_still_chunks`（create.rs::tests）、
  `detects_lockfiles_inside_allowlist`（file_walker.rs::tests，含
  大写文件名与普通 .json 不误伤断言）。

## Consequences

- regression121 门禁逐位持平：hit1=0.9008 / hit5=1.0 / mrr=0.9417 /
  errors=0（结果文件 `results/admission_nul_lockfile.json`，对照
  `baseline_pre_admission.json`）。
- 真实验证：2000 条目 `package-lock.json` 的仓库中搜
  `lockfileVersion` 零命中（未索引）；含 NUL 的 `corrupt.json`
  不产出 chunk；`tsconfig.json`/`package.json`/普通源文件不受影响。
- 成本：每文件一次 `contains('\0')` 内存扫描，1MB 上限内可忽略。
- 影响面：cache stamp 语义不变（文件仍入 stamp，只是零 chunk），
  增量刷新路径无需感知。
