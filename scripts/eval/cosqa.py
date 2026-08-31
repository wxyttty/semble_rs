#!/usr/bin/env python3
"""CoIR cosqa evaluation for semble_rs - single-process harness.

Runs all queries through ONE `semble_rs bench` invocation (index and models
load once per eval, no per-query subprocesses). Metrics: NDCG@10, MRR,
Hit@5/10 with doc-level relevance (gold doc id == result file stem).

Modes:
  small  index = the 500 test corpus docs (handoff-comparable)
  full   index = all 20,604 corpus docs; queries = the 500 test pairs
  dev    index = full corpus; queries = fixed 500 train pairs
         (scripts/eval/cosqa_dev500.json) - use for iteration, never for
         the final reported number.

Usage:
  python3 scripts/eval/cosqa.py --mode dev [--bin target/release/semble_rs]
      [--details out.json] [--out summary.json]
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pyarrow.parquet as pq

# Heavy evals must never run concurrently: each holds a 1-2GB index+model
# process, and stacked invocations (or orphans from killed wrappers) caused
# a multi-GB memory incident. One flock serializes every harness in this
# repo; a second caller blocks until the first finishes instead of stacking.
EVAL_LOCK = Path(tempfile.gettempdir()) / "semble_eval.lock"


@contextmanager
def run_eval_locked():
    EVAL_LOCK.touch(exist_ok=True)
    with open(EVAL_LOCK, "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)

SNAP = Path(
    "/Users/wxy/.cache/huggingface/hub/datasets--CoIR-Retrieval--cosqa/"
    "snapshots/0846fa3b963a21bead36e9fab61451fc83b777a6"
)
EXT = {"PYTHON": "py", "JAVA": "java", "JAVASCRIPT": "js", "TYPESCRIPT": "ts",
       "GO": "go", "PHP": "php", "RUBY": "rb", "KOTLIN": "kt", "CSHARP": "cs"}


def load():
    test = pq.read_table(SNAP / "data/test-00000-of-00001.parquet").to_pylist()
    corpus = pq.read_table(SNAP / "corpus/corpus-00000-of-00001.parquet").to_pylist()
    queries = pq.read_table(SNAP / "queries/queries-00000-of-00001.parquet").to_pylist()
    cmap = {c["_id"]: c for c in corpus}
    qmap = {q["_id"]: q for q in queries}
    return test, cmap, qmap


def build_inputs(mode: str):
    test, cmap, qmap = load()
    if mode == "small":
        docs = {}
        pairs = []
        for p in test:
            doc = cmap[p["corpus-id"]]
            docs[doc["_id"]] = (doc["text"], doc["language"] or "PYTHON")
            pairs.append((p["query-id"], p["corpus-id"]))
    elif mode == "dev":
        pairs = [(p["query-id"], p["corpus-id"])
                 for p in json.load(open(Path(__file__).parent / "cosqa_dev500.json"))]
        docs = {c["_id"]: (c["text"], c["language"] or "PYTHON") for c in cmap.values()}
    else:  # full
        docs = {c["_id"]: (c["text"], c["language"] or "PYTHON") for c in cmap.values()}
        pairs = [(p["query-id"], p["corpus-id"]) for p in test]
    return docs, pairs, qmap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["small", "full", "dev"], default="dev")
    ap.add_argument("--bin", default="target/release/semble_rs")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--details", help="write per-query detail JSON here")
    ap.add_argument("--out", help="write summary JSON here")
    args = ap.parse_args()

    docs, pairs, qmap = build_inputs(args.mode)
    # Persistent corpus dir keyed by mode: the on-disk corpus is deterministic,
    # so reusing it also reuses the semble_rs index cache - repeat evals warm
    # start in seconds instead of re-encoding 20k docs per run.
    tmp = Path(tempfile.gettempdir()) / f"semble-cosqa-{args.mode}"
    tmp.mkdir(exist_ok=True)
    corpus_dir = tmp / "corpus"
    expected = len(docs)
    if not corpus_dir.exists() or sum(1 for _ in corpus_dir.iterdir()) != expected:
        corpus_dir.mkdir(exist_ok=True)
        for doc_id, (text, lang) in docs.items():
            ext = EXT.get(lang.upper(), "txt")
            (corpus_dir / f"{doc_id}.{ext}").write_text(text, encoding="utf-8")

    queries_path = tmp / "queries.jsonl"
    with open(queries_path, "w") as f:
        for qid, _ in pairs:
            text = qmap[qid]["text"].replace("\n", " ")
            f.write(json.dumps({"qid": qid, "text": text}) + "\n")

    # ONE process for the whole eval: index + models load exactly once.
    # Popen + finally-kill: if this wrapper dies (Ctrl-C, user kill, my own
    # harness mistake), the bench child must die with it instead of becoming
    # a multi-GB orphan; run_eval_locked serializes concurrent invocations.
    # RSS sampler: samples THIS eval's bench child every 0.5s and logs the
    # running peak - the memory accounting comes from the exact script that
    # runs the eval, not from a side measurement.
    sampler_log = tmp / "rss_sampler.log"
    stop = threading.Event()

    def sample_rss():
        peak = 0
        fpeak = 0
        tick = 0
        with open(sampler_log, "w") as log:
            while not stop.is_set() and proc.poll() is None:
                try:
                    out = subprocess.run(
                        ["ps", "-o", "rss=", "-p", str(proc.pid)],
                        capture_output=True, text=True,
                    ).stdout.strip()
                    rss_mb = int(out) / 1024 if out else 0
                    peak = max(peak, rss_mb)
                    # Every 4th sample (~2s): physical footprint - the number
                    # Activity Monitor's Memory column shows. Metal/IOKit
                    # mappings and compressed pages live here, not in RSS.
                    foot = ""
                    tick += 1
                    if tick % 4 == 0:
                        vm = subprocess.run(
                            ["vmmap", "--summary", str(proc.pid)],
                            capture_output=True, text=True,
                        ).stdout
                        for line in vm.splitlines():
                            if line.strip().startswith("Physical footprint:"):
                                val = line.split(":")[1].strip().split()[0]
                                mult = {"G": 1024.0, "M": 1.0, "K": 1 / 1024}
                                for suf, m in mult.items():
                                    if val.endswith(suf):
                                        fmb = float(val[:-1]) * m
                                        fpeak = max(fpeak, fmb)
                                        foot = f" footprint={fmb/1024:.2f}GB"
                                        break
                                break
                    log.write(f"{time.strftime('%H:%M:%S')} {rss_mb:.0f}MB peak={peak:.0f}MB{foot}\n")
                    log.flush()
                except Exception:
                    pass
                stop.wait(0.5)
            log.write(f"FINAL rss_peak={peak:.0f}MB footprint_peak={fpeak/1024:.2f}GB\n")

    with run_eval_locked():
        proc = subprocess.Popen(
            [args.bin, "bench", str(corpus_dir), "--queries", str(queries_path),
             "--top-k", str(args.k)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env={**os.environ, "SEMBLE_RS_TIMING": "1"},
        )
        watcher = threading.Thread(target=sample_rss, daemon=True)
        watcher.start()
        try:
            stdout, stderr = proc.communicate(timeout=3600)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
        except BaseException:
            proc.kill()
            proc.communicate()
            raise
        finally:
            stop.set()
            watcher.join(timeout=2)
    if proc.returncode != 0:
        print("bench failed:", stderr[-500:])
        raise SystemExit(1)
    for line in stderr.splitlines():
        if "[semble_rs mem]" in line:
            print(line, file=sys.stderr)

    pair_gold = dict(pairs)
    rank_by_qid: dict[str, int | None] = {}
    detail_rows: list[dict] = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row["qid"]
        gold = pair_gold.get(qid)
        if gold is None:
            continue
        rank = None
        results = []
        for pos, item in enumerate(row.get("results", row.get("docs", []))[: args.k], 1):
            path = item["path"] if isinstance(item, dict) else item
            stem = Path(path).stem
            results.append({"pos": pos, "doc": stem})
            if stem == gold and rank is None:
                rank = pos
        rank_by_qid[qid] = rank
        detail_rows.append({"qid": qid, "query": qmap[qid]["text"], "gold": gold,
                            "rank": rank, "results": results})


    ndcg = mrr = 0.0
    hit5 = hit10 = 0
    n = len(pairs)
    for qid, _ in pairs:
        r = rank_by_qid.get(qid)
        if r is None:
            continue
        ndcg += 1.0 / math.log2(r + 1)
        mrr += 1.0 / r
        hit5 += r <= 5
        hit10 += r <= 10
    summary = {"n": n, "mode": args.mode, "ndcg10": ndcg / n, "mrr": mrr / n,
               "hit5": hit5 / n, "hit10": hit10 / n}
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=1))
    if args.details:
        Path(args.details).write_text(json.dumps(detail_rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
