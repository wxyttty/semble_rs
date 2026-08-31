"""T3 (+/- LateOn rerank) on Chinese benchmarks (jc-zh, oc-zh).

Pipeline: semble_rs first-stage (T3 model, top-30) -> [optional] LateOn
MaxSim rerank over candidate chunks -> top-5. Scoring identical to the
6-point rubric runners.

Usage: python run_zh_rerank.py --benchmark jc|oc --rerank none|lateon [--out F]
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

BIN = "/Users/wxy/code/codesearch/semble_rs/target/release/semble_rs"
DEFAULT_MODEL = "/Users/wxy/code/codesearch/qwen3-m2v/models/T3-tokenlearn-vq10k"
HEADER_RE = re.compile(r"^##\s+\d+\.\s+(\S+?):(\d+)-(\d+)(?:\s|$)")

BENCH = {
    "jc": ("/Users/wxy/code/jcfx-retrieval-eval/queries.jsonl", "/Users/wxy/code/jcfx-monorepo"),
    "oc": ("/Users/wxy/code/openclaw-retrieval-eval/queries.jsonl", "/Users/wxy/code/openclaw"),
    "jc-en": ("/Users/wxy/code/jcfx-retrieval-eval/queries.en.jsonl", "/Users/wxy/code/jcfx-monorepo"),
    "oc-en": ("/Users/wxy/code/openclaw-retrieval-eval/queries.en.jsonl", "/Users/wxy/code/openclaw"),
    "arch": ("/Users/wxy/code/archify-retrieval-eval/queries.jsonl", "/Users/wxy/code/archify"),
    "arch-en": ("/Users/wxy/code/archify-retrieval-eval/queries.en.jsonl", "/Users/wxy/code/archify"),
}


def first_stage(query: str, repo: str, k: int, model: str) -> list[dict]:
    cmd = [BIN, "search", query, repo, "-k", str(k), "--model", model]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    results, cur = [], None
    for line in r.stdout.splitlines():
        m = HEADER_RE.match(line)
        if m:
            cur = {"file_path": m.group(1), "start_line": int(m.group(2)), "end_line": int(m.group(3)), "content": ""}
            results.append(cur)
        elif cur is not None and line.startswith("  L"):
            cur["content"] += line[2:] + "\n"
    return results


def rerank_lateon(query: str, results: list[dict], st) -> list[dict]:
    """MaxSim rerank: score query vs each candidate chunk text, sort desc."""
    docs = [r["content"].strip() or r["file_path"] for r in results]
    if not docs:
        return results
    q_emb = st.encode([query], prompt_name="query")
    d_emb = st.encode(docs)
    scores = st.similarity(q_emb, d_emb)[0].tolist()
    paired = list(zip(results, scores))
    paired.sort(key=lambda rs: rs[1], reverse=True)
    return [r for r, _ in paired]


def path_hits(expected: str, file_path: str) -> bool:
    return file_path == expected or file_path.startswith(expected + "/")


def compute_scores(q, results) -> dict:
    top5 = results[:5]
    top5_files = [r["file_path"] for r in top5]
    top1_file = top5_files[0] if top5_files else ""
    expected = q.get("expected_files", [])
    must_contain = q.get("must_contain", [])
    expected_lines = q.get("expected_lines", {})
    trap = q.get("trap", [])

    top1_score = 0
    if results:
        if expected and path_hits(expected[0], top1_file):
            top1_score = 2
        elif any(path_hits(e, top1_file) for e in expected):
            top1_score = 1
    recall_score = 2
    if expected:
        hit = sum(1 for e in expected if any(path_hits(e, f) for f in top5_files))
        if len(expected) == 1:
            recall_score = 2 if hit == 1 else 0
        else:
            recall_score = 0 if hit == 0 else (1 if hit < len(expected) else 2)
    combined = " ".join(r["content"] + " " + r["file_path"] for r in top5)
    if must_contain:
        ratio = sum(1 for kw in must_contain if kw in combined) / len(must_contain)
        usability = 2 if ratio >= 0.66 else (1 if ratio >= 0.33 else 0)
    else:
        usability = 2 if results else 0
    bonus = 0.0
    if expected_lines and results:
        for r in top5:
            sl, el = r.get("start_line"), r.get("end_line")
            for exp_path, (es, ee) in expected_lines.items():
                if path_hits(exp_path, r["file_path"]) and not (el < es or sl > ee):
                    bonus += 0.5
                    break
            if bonus >= 0.5:
                break
    bonus = min(bonus, 1.0)
    penalty = 0.0
    if trap and top1_file and any(path_hits(t, top1_file) for t in trap):
        usability = max(0, usability - 0.5)
        penalty += 0.5
    return {
        "top1_score": top1_score, "recall_score": recall_score, "usability": usability,
        "bonus": bonus, "penalty": penalty,
        "total": top1_score + recall_score + usability + bonus - penalty,
        "top1_file": top1_file,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["jc", "oc", "jc-en", "oc-en", "arch", "arch-en"], required=True)
    ap.add_argument("--rerank", choices=["none", "lateon"], default="none")
    ap.add_argument("--pool", type=int, default=30)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    qpath, repo = BENCH[a.benchmark]
    queries = []
    with open(qpath, encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))

    st = None
    if a.rerank == "lateon":
        from sentence_transformers import MultiVectorEncoder
        st = MultiVectorEncoder("lightonai/LateOn-Code-edge")
        st.to("cpu")  # MPS varying-length loops leak; rerank is small enough on CPU

    rows = []
    for i, q in enumerate(queries, 1):
        results = first_stage(q["query"], repo, a.pool, a.model)
        if st is not None:
            results = rerank_lateon(q["query"], results, st)
        s = compute_scores(q, results)
        rows.append({"id": q["id"], "query": q["query"], **s})
        print(f"[{i:02d}/{len(queries)}] {q['id']} total={s['total']:.1f} top1={s['top1_file'] or '-'}", flush=True)

    total = sum(r["total"] for r in rows)
    n = len(rows)
    summary = {
        "label": f"{a.benchmark}-{Path(a.model).name}-{a.rerank}",
        "queries": n, "total": total, "pct": round(total / (6 * n) * 100, 1),
        "top1_hit": sum(1 for r in rows if r["top1_score"] == 2),
        "top5_any": sum(1 for r in rows if r["recall_score"] >= 1),
        "top5_full": sum(1 for r in rows if r["recall_score"] == 2),
        "trapped": sum(1 for r in rows if r["penalty"] > 0),
    }
    print(json.dumps(summary, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
