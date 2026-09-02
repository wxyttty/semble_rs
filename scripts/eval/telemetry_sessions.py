#!/usr/bin/env python3
"""Reconstruct agent search-chains from semble telemetry and infer outcomes.

semblo cannot observe the agent's read/grep/edit - its telemetry only covers
its own tool calls. This script turns the session-tagged stream into the
real-world eval material the token-savings file cannot: per-intent outcome
labels and turns-to-resolve, derived from the *sequence* of semble calls.

Input: JSONL records written by src/telemetry.rs
  search  {kind,id,session,ts,source,repo,query,top_k,elapsed_ms,results:[{file_path,...}]}
  touch   {kind,id,session,ts,source,repo,tool,anchor,files:[...]}
  feedback{kind,session,ts,record_id,rating,note}

Outcome per search (documented in .agents/notes/.../agent-outcome-telemetry):
  resolved        a later touch anchors on this search's top file (agent acted on it)
  helped_localize this search's file is the one a LATER search/touch converged on
  partial         a refinement search follows (high query overlap) before resolution
  no_value        a wholly different query / repo switch follows, nothing touched it
  session_end     last event, nothing adopted it - ambiguous, NOT called no_value

Weak supervision: a feedback rating on a search's record_id overrides inference
  (4-5 resolved, 2-3 partial, 0-1 no_value).

Usage:
  # analyze real data (default: cwd/.semble + ~/.semble), agent traffic only
  python3 scripts/eval/telemetry_sessions.py [--include-cli] [--gap-seconds 900]
  # point at an explicit file
  python3 scripts/eval/telemetry_sessions.py --in /path/telemetry.jsonl --out table.json
  # self-test the classifier on synthetic chains
  python3 scripts/eval/telemetry_sessions.py --selftest
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import sys
from collections import defaultdict, Counter
from pathlib import Path

_TOKEN = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(q: str) -> set[str]:
    return {t.lower() for t in _TOKEN.findall(q)}


def parse_ts(s: str) -> float:
    try:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        # touch/search ts are RFC3339; fall back to epoch seconds if numeric
        try:
            return float(s)
        except Exception:
            return 0.0


def load_records(paths: list[str]) -> list[dict]:
    rows = []
    for p in paths:
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                v = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(v, dict):  # tolerant: skip non-object / corrupt lines
                rows.append(v)
    return rows


def top_files(search: dict, n: int = 5) -> set[str]:
    return {r["file_path"] for r in search.get("results", [])[:n]}


def intent_similarity(a: str, b: str) -> float:
    ta, tb = tokenize(a), tokenize(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    return inter / min(len(ta), len(tb))


def classify_intent(events: list[dict]) -> list[dict]:
    """events: chronological search+touch in ONE intent (same session/repo).
    Returns per-search annotated dicts."""
    searches = [e for e in events if e["kind"] == "search"]
    touches = [e for e in events if e["kind"] == "touch"]
    out = []
    for i, s in enumerate(searches):
        stf = top_files(s)
        after = [e for e in events if parse_ts(e["ts"]) > parse_ts(s["ts"]) or
                 (parse_ts(e["ts"]) == parse_ts(s["ts"]) and e is not s and
                  events.index(e) > events.index(s))]
        # adoption: a later touch anchors/returns one of this search's top files
        adopted_files = set()
        for t in after:
            if t["kind"] != "touch":
                continue
            touched = set(t.get("files", []))
            if t.get("anchor"):
                touched.add(t["anchor"])
            adopted_files |= (touched & stf)
        # the final file the whole intent converged on (last adopted / last touch)
        outcome, why = infer_outcome(s, i, searches, after, adopted_files, stf)
        out.append({
            "id": s.get("id"), "query": s.get("query"), "outcome": outcome,
            "why": why, "n_results": len(s.get("results", [])),
            "top_files": sorted(stf)[:3], "turn_index": i,
        })
    return out


def infer_outcome(s, i, searches, after, adopted_files, stf) -> tuple[str, str]:
    # 1) direct adoption: agent reached for one of THIS search's top files
    if adopted_files:
        # was this the search that first surfaced the eventually-used file?
        return ("resolved", f"later action touched {sorted(adopted_files)[:2]}")
    # 2) refinement: the immediately next search shares most tokens -> partial
    nxt = searches[i + 1] if i + 1 < len(searches) else None
    if nxt is not None:
        sim = intent_similarity(s.get("query", ""), nxt.get("query", ""))
        # does the NEXT search converge on a file that later gets adopted?
        nxt_adopted = any(
            (set(t.get("files", [])) | {t.get("anchor")}) & top_files(nxt)
            for t in after if t["kind"] == "touch"
        )
        if sim >= 0.5 and nxt_adopted:
            # this one didn't resolve but steered toward the winning file
            if top_files(nxt) & stf:
                return ("helped_localize", "overlapping file led to adopted next search")
            return ("partial", "refined by next search which resolved")
        if sim >= 0.5:
            return ("partial", f"next search is a refinement (sim={sim:.2f})")
        # very different next query and nothing adopted this one -> no_value
        if sim < 0.15:
            return ("no_value", "next query unrelated, nothing adopted")
    # 3) last event in intent, nothing adopted -> ambiguous, be honest
    return ("session_end", "chain ended, no adoption observed")


def finalize_intents(by_session, fb, gap) -> dict:
    """Cleaner single-pass segmentation (replaces the draft above)."""
    intents = []
    for sid, evs in by_session.items():
        evs = sorted(evs, key=lambda e: parse_ts(e["ts"]))
        groups = []
        cur = []
        cur_repo = None
        prev_ts = None
        for e in evs:
            repo = e.get("repo")
            t = parse_ts(e["ts"])
            if cur and (repo != cur_repo or (prev_ts is not None and t - prev_ts > gap)):
                groups.append(cur)
                cur = []
            cur.append(e)
            cur_repo, prev_ts = repo, t
        if cur:
            groups.append(cur)
        for gi, chunk in enumerate(groups):
            ann = classify_intent(chunk)
            for a in ann:
                rid = a.get("id")
                if rid in fb:
                    rating = fb[rid]
                    a["outcome"] = ("resolved" if rating >= 4 else
                                    "partial" if rating >= 2 else "no_value")
                    a["why"] = f"feedback rating={rating} (overrides inference)"
            ttr = next((a["turn_index"] + 1 for a in ann if a["outcome"] == "resolved"), None)
            first_search = next((a for a in ann if a["turn_index"] == 0), None)
            first_hit = bool(first_search and first_search["outcome"] == "resolved")
            intents.append({
                "session": sid, "intent_index": gi,
                "n_searches": len(ann), "turns_to_resolve": ttr,
                "first_search_resolved": first_hit,
                "searches": ann,
            })
    return {"intents": intents}


def summarize(intents: list[dict]) -> dict:
    oc = Counter()
    for it in intents:
        for s in it["searches"]:
            oc[s["outcome"]] += 1
    resolved = [it for it in intents if it["turns_to_resolve"]]
    ttr = [it["turns_to_resolve"] for it in resolved]
    first_hit = sum(1 for it in intents if it["first_search_resolved"])
    n = len(intents)
    return {
        "intents": n,
        "searches": sum(oc.values()),
        "outcome_dist": dict(oc),
        "resolved_intents": len(resolved),
        "avg_turns_to_resolve": round(sum(ttr) / len(ttr), 2) if ttr else None,
        "first_search_resolved_rate": round(first_hit / n, 3) if n else None,
    }


def selftest() -> int:
    """Assert the classifier on synthetic chains (ts seconds)."""
    def S(i, q, files, t):
        return {"kind": "search", "id": i, "session": "x", "ts": f"2026-01-01T00:00:{t:02d}+00:00",
                "source": "mcp", "repo": "r", "query": q, "top_k": 5,
                "results": [{"file_path": f} for f in files]}
    def T(tool, anchor, files, t):
        return {"kind": "touch", "id": f"t{t}", "session": "x", "ts": f"2026-01-01T00:00:{t:02d}+00:00",
                "source": "mcp", "repo": "r", "tool": tool, "anchor": anchor, "files": files}
    cases = []
    # 1) search then deps on its top file -> resolved
    cases.append((([S("a", "auth flow", ["src/auth.rs"], 0), T("deps", "src/auth.rs", ["src/auth.rs"], 5)],
                   {"a": "resolved"})))
    # 2) two overlapping searches then touch second's file -> partial then resolved
    cases.append((([S("a", "cache eviction", ["src/cache.rs"], 0),
                   S("b", "cache eviction policy", ["src/lru.rs"], 10),
                   T("navigate", "lru", ["src/lru.rs"], 15)],
                   {"a": "partial", "b": "resolved"})))
    # 3) search then totally different, nothing adopted
    cases.append((([S("a", "quantum tunneling setup", ["src/q.rs"], 0),
                   S("b", "database connection pooling", ["src/db.rs"], 30)],
                   {"a": "no_value"})))
    # 4) single search, session ends, nothing adopted
    cases.append((([S("a", "parse config file", ["src/cfg.rs"], 0)], {"a": "session_end"})))
    fails = 0
    for events, expect in cases:
        ann = classify_intent(events)
        for a in ann:
            want = expect.get(a["id"])
            if want is not None and a["outcome"] != want:
                print(f"FAIL {a['id']}: got {a['outcome']} want {want} (q={a['query']})"); fails += 1
            else:
                print(f"ok   {a['id']}: {a['outcome']:<14} [{a['why']}]")
    print("SELFTEST", "PASS" if fails == 0 else f"FAIL ({fails})")
    return 1 if fails else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", nargs="*", default=None)
    ap.add_argument("--include-cli", action="store_true", help="also analyze cli-bench traffic")
    ap.add_argument("--gap-seconds", type=float, default=900.0)
    ap.add_argument("--out", help="write full intent table JSON here")
    ap.add_argument("--table", action="store_true", help="print per-search rows")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest())

    paths = args.inp or []
    if not paths:
        cwd = Path.cwd() / ".semble" / "telemetry.jsonl"
        home = Path.home() / ".semble" / "telemetry.jsonl"
        proj = list(glob.glob(str(Path.home() / ".semble" / "**" / "telemetry.jsonl"), recursive=True))
        paths = [str(x) for x in {cwd, home}.union(set(Path(p) for p in proj)) if os.path.exists(x)]
    rows = load_records(paths)
    if not rows:
        print("no telemetry records found in:", paths, file=sys.stderr)
        sys.exit(2)
    by_session = defaultdict(list)
    for r in rows:
        if r.get("kind") not in ("search", "touch"):
            continue
        if not args.include_cli and str(r.get("source", "")).startswith("cli"):
            continue
        by_session[r.get("session", "default")].append(r)
    fb = {r["record_id"]: r["rating"] for r in rows
          if r.get("kind") == "feedback" and r.get("record_id")}
    result = finalize_intents(by_session, fb, args.gap_seconds)
    summary = summarize(result["intents"])
    summary["source_files"] = paths
    print(json.dumps(summary, indent=1))
    if args.table:
        print("\nsession            idx out            why")
        for it in result["intents"]:
            for s in it["searches"]:
                print(f"{it['session'][:18]:18s} {s['turn_index']:<3d} {s['outcome']:<14s} {s['why']}"[:100])
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
