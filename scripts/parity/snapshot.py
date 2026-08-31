#!/usr/bin/env python3
"""Snapshot top-k search output for parity diffing across a binary swap.

Usage: python3 scripts/parity/snapshot.py <output.json>
Compares nothing itself; run before and after a change and diff the files.
Canonical form per result: [round(score, 6), file_path, start_line, end_line].
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
BIN = REPO_ROOT / "target" / "release" / "semble_rs"
QUERIES = HERE / "queries.tsv"


def main() -> None:
    args = sys.argv[1:]
    bin_path = BIN
    out_path = args[0]
    if len(args) > 2 and args[0] == "--bin":
        bin_path = Path(args[1])
        out_path = args[2]
    out_path = Path(out_path)
    snapshot: dict[str, list] = {}
    for line in QUERIES.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        repo, query = line.split("\t", 1)
        key = f"{repo}::{query}"
        proc = subprocess.run(
            [str(bin_path), "search", query,
             repo if repo == "." else str(Path.home() / "code" / repo),
             "--json", "-k", "10"],
            capture_output=True, text=True, timeout=300,
        )
        if proc.returncode != 0:
            snapshot[key] = [{"error": proc.stderr[-200:]}]
            continue
        results = []
        for item in json.loads(proc.stdout):
            c = item["chunk"]
            results.append([
                round(float(item["score"]), 6),
                c["file_path"], c["start_line"], c["end_line"],
            ])
        snapshot[key] = results
    Path(out_path).write_text(json.dumps(snapshot, ensure_ascii=False, indent=1))
    n = sum(len(v) for v in snapshot.values())
    errs = sum(1 for v in snapshot.values() if v and "error" in v[0])
    print(f"snapshot written: {out_path} queries={len(snapshot)} results={n} errors={errs}")


if __name__ == "__main__":
    main()
