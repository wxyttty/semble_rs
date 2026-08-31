"""cosqa dev500 through the full semble stack (BM25+semantic+heuristics+LateOn).

Modes:
  off    -> SEMBLE_RERANK=off (pure first-stage + heuristics)
  blend  -> default w=0.10 blend
  full   -> SEMBLE_RERANK_WEIGHT=1.0
Index is reused across modes (same corpus dir).
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

BIN = "/Users/wxy/code/codesearch/semble_rs/target/release/semble_rs"
HDR = re.compile(r"^##\s+\d+\.\s+(\S+?):(\d+)-(\d+)")

def evaluate(queries, pairs, repo, model, k=10, env_extra=None):
    gold = {}
    for qid, did, sc in pairs:
        if sc > 0:
            gold.setdefault(qid, set()).add(did)
    env = dict(os.environ)
    if env_extra: env.update(env_extra)
    scores, r1 = [], []
    n_r, n_m = 0, 0
    for i, q in enumerate(queries, 1):
        cmd = [BIN, "search", q["text"], repo, "-k", str(k)]
        if model != "default":
            cmd += ["--model", model]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
        ret = [m.group(1) for l in r.stdout.splitlines() if (m := HDR.match(l))]
        g = {f"{d}.py" for d in gold.get(q["_id"], set())}
        hits = [1.0 if d in g else 0.0 for d in ret]
        dcg = sum(h / __import__('math').log2(p + 1) for p, h in enumerate(hits, 1))
        idcg = sum(1.0 / __import__('math').log2(p + 1) for p in range(1, min(len(g), k) + 1))
        scores.append(dcg / idcg if idcg else 0.0)
        r1.append(1.0 if any(hits[:10]) else 0.0)
        n_r += r1[-1]
        n_m += (1.0 / (hits.index(1.0) + 1) if 1.0 in hits else 0.0)
        if i % 50 == 0:
            print(f"[{i}/{len(queries)}] R@10={n_r/i:.3f}", flush=True)
    return {"n": len(queries), "R@10": round(n_r/len(queries), 4), "MRR": round(n_m/len(queries), 4),
            "NDCG@10": round(sum(scores)/len(scores), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/wxy/code/codesearch/qwen3-m2v/models/T3-tokenlearn-vq10k")
    ap.add_argument("--mode", choices=["off", "blend", "full"], required=True)
    ap.add_argument("--limit", type=int, default=500)
    a = ap.parse_args()
    Path("results").mkdir(exist_ok=True)
    tag = "potion" if a.model == "default" else Path(a.model).name
    out = f"results/cosqa-{tag}-{a.mode}.json"
    if Path(out).exists():
        print("exists, skip:", out); return
    queries = [json.loads(l) for l in open("data/cosqa_test_queries.jsonl")][:a.limit]
    pairs = [(r["query-id"], r["corpus-id"], r["score"]) for r in (json.loads(l) for l in open("data/cosqa_test_pairs.jsonl"))]
    extra = {"SEMBLE_RERANK": "off"} if a.mode == "off" else ({"SEMBLE_RERANK_WEIGHT": "1.0"} if a.mode == "full" else {})
    res = evaluate(queries, pairs, "data/cosqa_corpus", a.model, env_extra=extra)
    tag = "potion" if a.model == "default" else Path(a.model).name
    res["label"] = f"cosqa-{tag}-{a.mode}"
    res["mode"] = a.mode
    json.dump({"summary": res}, open(out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
