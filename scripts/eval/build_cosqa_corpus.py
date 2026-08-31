"""Materialize the cosqa retrieval corpus as individual .py files so the
semble stack (BM25 + semantic + heuristics) can be evaluated on it.

Source: HF dataset CoIR-Retrieval/cosqa (corpus split; ~20604 python snippets,
cached at ~/.cache/huggingface/hub/datasets--CoIR-Retrieval--cosqa, 3.2M).
Output: cosqa_corpus/d<corpus-id>.py  (written next to this script).

Usage: python3 build_cosqa_corpus.py [--out cosqa_corpus]
"""
import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cosqa_corpus")
    a = ap.parse_args()

    import glob
    import json

    import pyarrow.parquet as pq

    cache = Path.home() / ".cache/huggingface/hub/datasets--CoIR-Retrieval--cosqa"
    parts = sorted(glob.glob(str(cache / "**" / "corpus*.parquet"), recursive=True))
    if not parts:
        from datasets import load_dataset  # noqa: F401  (fallback only)

        ds = load_dataset("CoIR-Retrieval/cosqa")["corpus"]
        rows = ds.to_pandas().to_dict("records")
    else:
        rows = []
        for f in parts:
            rows.extend(pq.read_table(f).to_pylist())

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for r in rows:
        cid = r.get("_id") or r.get("id") or r.get("corpus-id")
        text = r.get("text", "")
        if not cid:
            continue
        name = str(cid)
        if not name.endswith(".py"):
            name = f"{name}.py"
        (out / name).write_text(text or "", encoding="utf-8")
        n += 1
    print(f"wrote {n} files -> {out}")
    # relevance judgments for dev500 (needed by eval_cosqa_stack.py)
    qparts = sorted(glob.glob(str(cache / "**" / "queries*.parquet"), recursive=True))
    tparts = sorted(glob.glob(str(cache / "**" / "test*.parquet"), recursive=True))
    if qparts and not (out.parent / "cosqa_test_queries.jsonl").exists():
        with open(out.parent / "cosqa_test_queries.jsonl", "w", encoding="utf-8") as f:
            for r in pq.read_table(qparts[0]).to_pylist():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("wrote cosqa_test_queries.jsonl")
    if tparts and not (out.parent / "cosqa_test_pairs.jsonl").exists():
        with open(out.parent / "cosqa_test_pairs.jsonl", "w", encoding="utf-8") as f:
            for r in pq.read_table(tparts[0]).to_pylist():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("wrote cosqa_test_pairs.jsonl")


if __name__ == "__main__":
    main()
