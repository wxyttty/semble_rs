#!/usr/bin/env python3
"""BEIR-format MTEB retrieval eval for semble_rs (BRIGHT / CodeSearchNet / CoIR...).

Runs all queries through ONE `semble_rs bench` invocation (single-process
harness, same pattern as cosqa.py). Dataset is any HuggingFace repo with
BEIR-style directories: {subset}-corpus, {subset}-queries, {subset}-qrels,
each one or more parquet files with columns:
  corpus:  _id, text [, title]
  queries: _id, text   (CodeSearchNet uses `id`; normalized on load)
  qrels:   query-id, corpus-id, score

Corpus docs are materialized as local files named `<doc-id>.<ext>` so
semble_rs indexes them exactly like a real repo. Doc-id ↔ filename is
1:1 and reversible, so gold matching works on file stems.

Usage:
  python3 scripts/eval/beir_eval.py --dataset mteb/BrightRetrieval \
      --subset stackoverflow [--bin target/release/semble_rs] \
      [--k 10] [--out summary.json] [--details d.json]

CodeSearchNetRetrieval has no qrels dirs; gold = query's own corpus id
(query id == gold doc id, same convention as cosqa single-gold matching).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pyarrow.parquet as pq
import urllib.request

EVAL_LOCK = Path(tempfile.gettempdir()) / "semble_eval.lock"

EXT = {
    "GO": "go", "JAVA": "java", "JAVASCRIPT": "js", "PHP": "php",
    "PYTHON": "py", "RUBY": "rb", "RUST": "rs", "KOTLIN": "kt",
    "SQL": "sql", "JSON": "json", "YAML": "yaml", "HTML": "html",
    "MARKDOWN": "md", "TEXT": "md", "SHELL": "sh", "CSHARP": "cs",
    "CPP": "cpp", "C": "c",
}


@contextmanager
def run_eval_locked():
    EVAL_LOCK.touch(exist_ok=True)
    with open(EVAL_LOCK, "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def hf_list_parquet(dataset: str, subdir: str | None = None) -> list[str]:
    url = f"https://huggingface.co/api/datasets/{dataset}"
    with urllib.request.urlopen(url, timeout=30) as r:
        meta = json.load(r)
    files = [s["rfilename"] for s in meta.get("siblings", [])
             if s["rfilename"].endswith(".parquet")]
    if subdir:
        # match subdir as path prefix, but only the first path segment equal
        # (so 'corpus' matches 'corpus/x.parquet', not 'corpus_backup/...').
        prefix = subdir if subdir.endswith("/") else subdir + "/"
        cand = [f for f in files if f.startswith(prefix)]
        if not cand:
            cand = [f for f in files if f.split("/", 1)[0] == subdir.rstrip("/")]
        files = cand
    return sorted(files)


def hf_download(dataset: str, path: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    url = f"https://huggingface.co/datasets/{dataset}/resolve/main/{path}"
    tmp = dest.with_suffix(".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.rename(dest)
            return dest
        except Exception as e:
            if attempt == 2:
                raise
            print(f"retry {dataset}/{path}: {e}", file=sys.stderr)
            time.sleep(2)
    raise RuntimeError("unreachable")


def load_split(dataset: str, subdir: str, cache: Path) -> list[dict]:
    files = hf_list_parquet(dataset, subdir)
    if not files:
        # flat single-piece layout: try the trailing role segment alone
        # (e.g. 'code_transocean-corpus' -> 'corpus').
        role = subdir.rsplit("-", 1)[-1]
        if role in ("corpus", "queries", "qrels"):
            files = hf_list_parquet(dataset, role)
    if not files:
        return []
    rows: list[dict] = []
    for rel in files:
        local = cache / rel.replace("/", "_")
        hf_download(dataset, rel, local)
        rows.extend(pq.read_table(local).to_pylist())
    return rows


def norm_id(row: dict) -> str:
    return str(row.get("_id", row.get("id", "")))


def build_corpus(
    dataset: str, subset: str, cache: Path, force_ext: str | None = None
) -> tuple[Path, dict[str, str], str]:
    """Materialize corpus docs as files. Returns (dir, id->filename map, ext_mode)."""
    docs = load_split(dataset, f"{subset}-corpus", cache)
    if not docs:
        raise SystemExit(f"no corpus files for subset {subset}")
    has_lang = any("language" in d for d in docs[:50])
    ext_mode = "lang" if has_lang else None
    corpus_dir = cache / "corpus"
    corpus_dir.mkdir(exist_ok=True)
    id2file: dict[str, str] = {}
    for d in docs:
        doc_id = norm_id(d)
        text = d.get("text", "")
        if force_ext:
            ext = force_ext
        elif has_lang:
            lang = (d.get("language") or "TEXT").upper()
            ext = EXT.get(lang, "txt")
        else:
            # Doc ids already carry a path/extension (BRIGHT: snowflake_docs/flatten_4_0.txt)
            tail = doc_id.rsplit("/", 1)[-1]
            has_ext = "." in tail and len(tail.rsplit(".", 1)[1]) <= 8
            # semble_rs walker allowlist has no .txt; BRIGHT docs are
            # markdown/web text, so non-code extensions map to .md.
            ext = tail.rsplit(".", 1)[1] if has_ext else "md"
            if ext in ("txt", "text"):
                ext = "md"
        # Filesystem-safe flat name: doc id may contain '/'. Strip any id-embedded
        # extension first so the outer ".{ext}" never doubles up (x.txt.txt).
        # Cap length: CSN ids are full GitHub URLs with line anchors (>255 bytes).
        safe = doc_id.replace("/", "__")
        if "." in safe.rsplit("/", 1)[-1]:
            base, tail_ext = safe.rsplit(".", 1)
            if len(tail_ext) <= 8 and tail_ext.isalnum():
                safe = base
        if len(safe) > 180:
            import hashlib
            safe = safe[:120] + "-" + hashlib.md5(doc_id.encode()).hexdigest()[:16]
        fname = f"{safe}.{ext}"
        target = corpus_dir / fname
        # Only write when content differs. Unconditional rewrite bumps mtime and
        # busts semble_rs's stamp cache, forcing a full re-index on every eval
        # run (observed: 8.7k docs re-indexed ~15min each rerun). Content-addressed
        # skip keeps the warm index reusable across invocations.
        existing = target.read_text(encoding="utf-8", errors="ignore") if target.exists() else None
        if existing != text:
            target.write_text(text, encoding="utf-8")
        id2file[doc_id] = fname
    return corpus_dir, id2file, ("lang" if has_lang else "id")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="HF dataset id, e.g. mteb/BrightRetrieval")
    ap.add_argument("--subset", required=True, help="BEIR subset prefix, e.g. stackoverflow")
    ap.add_argument("--bin", default="target/release/semble_rs")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Cap query count (evenly-spaced subsample) for fast iteration "
        "on large-Q corpora. 0 = all queries.",
    )
    ap.add_argument("--label", default=None)
    ap.add_argument(
        "--force-ext",
        default=None,
        help="Force corpus file extension (py/java/js/sql/cpp). For code corpora "
        "without a language column, so tree-sitter chunking applies.",
    )
    ap.add_argument("--out", help="write summary JSON here")
    ap.add_argument("--details", help="write per-query detail JSON here")
    args = ap.parse_args()

    label = args.label or f"{args.dataset.split('/')[-1]}-{args.subset}"
    cache = Path(tempfile.gettempdir()) / "semble-beir" / label
    cache.mkdir(parents=True, exist_ok=True)

    print(f"[{label}] loading dataset...", flush=True)
    corpus_dir, id2file, ext_mode = build_corpus(
        args.dataset, args.subset, cache, args.force_ext
    )
    queries = load_split(args.dataset, f"{args.subset}-queries", cache)
    qrels_rows = load_split(args.dataset, f"{args.subset}-qrels", cache)

    self_gold = not qrels_rows
    gold_by_qid: dict[str, set[str]] = {}
    if self_gold:
        # CodeSearchNet convention: query id == its own gold doc id.
        for q in queries:
            gold_by_qid.setdefault(norm_id(q), {norm_id(q)})
    else:
        for r in qrels_rows:
            if int(r.get("score", 0)) > 0:
                gold_by_qid.setdefault(str(r["query-id"]), set()).add(str(r["corpus-id"]))

    # filter to queries that have gold docs
    queries = [q for q in queries if norm_id(q) in gold_by_qid]
    if args.limit and args.limit < len(queries):
        step = max(1, len(queries) // args.limit)
        queries = queries[::step][: args.limit]
    print(f"[{label}] queries={len(queries)} corpus={len(id2file)} "
          f"mode={'self-gold' if self_gold else 'qrels'}", flush=True)

    queries_path = cache / "queries.jsonl"
    with open(queries_path, "w") as f:
        for q in queries:
            f.write(json.dumps({"qid": norm_id(q), "text": q["text"].replace("\n", " ")}) + "\n")

    file2id = {v: k for k, v in id2file.items()}
    gold_files = {qid: {id2file[d] for d in golds if d in id2file}
                  for qid, golds in gold_by_qid.items()}

    def stem_matches(path: str, golds: set[str]) -> bool:
        fname = Path(path).name
        return fname in golds

    started = time.time()
    with run_eval_locked():
        proc = subprocess.Popen(
            [args.bin, "bench", str(corpus_dir), "--queries", str(queries_path),
             "--top-k", str(args.k)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env={**os.environ, "SEMBLE_RS_TIMING": "1"},
        )
        try:
            stdout, stderr = proc.communicate(timeout=7200)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
            raise SystemExit("bench timeout")
        except BaseException:
            proc.kill()
            proc.communicate()
            raise
    if proc.returncode != 0:
        print("bench failed:", stderr[-800:])
        raise SystemExit(1)
    elapsed = time.time() - started

    detail_rows: list[dict] = []
    ndcg = mrr = 0.0
    hit5 = hit10 = 0
    n = len(queries)
    no_result = 0
    for line in stdout.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row["qid"]
        golds = gold_files.get(qid)
        if not golds:
            continue
        rank = None
        results = []
        hits: list[int] = []
        for pos, item in enumerate(row.get("results", row.get("docs", []))[: args.k], 1):
            path = item["path"] if isinstance(item, dict) else item
            fname = Path(path).name
            ok = fname in golds
            hits.append(1 if ok else 0)
            results.append({"pos": pos, "doc": fname})
            if ok and rank is None:
                rank = pos
        if rank is None:
            no_result += 1
        if hits:
            dcg = sum(h / math.log2(p + 1) for p, h in enumerate(hits, 1))
            idcg = sum(1.0 / math.log2(p + 1) for p in range(1, min(len(golds), args.k) + 1))
            ndcg += dcg / idcg if idcg else 0.0
        if rank is not None:
            mrr += 1.0 / rank
            hit5 += rank <= 5
            hit10 += rank <= 10
        detail_rows.append({"qid": qid, "gold": sorted(golds), "rank": rank, "results": results})

    summary = {
        "label": label, "n": n, "k": args.k,
        "ndcg10": round(ndcg / n, 4), "mrr": round(mrr / n, 4),
        "hit5": round(hit5 / n, 4), "hit10": round(hit10 / n, 4),
        "no_hit_queries": no_result, "eval_seconds": round(elapsed, 1),
        "corpus_docs": len(id2file),
    }
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=1))
    if args.details:
        Path(args.details).write_text(json.dumps(detail_rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
