#!/usr/bin/env python3
"""semble_rs adapter for the oce-benchmark HTTP evaluator.

Speaks the four endpoints the evaluator uses and fronts a single
`semble_rs mcp` process (warm index, coverage backfill, optional reranker):

  POST /batch-upload               write blobs to the adapter workdir
  POST /agents/blob-status         always "all indexed"
  POST /find-missing               always "nothing missing"
  POST /agents/codebase-retrieval  -> semble search -> formatted_retrieval text

formatted_retrieval mirrors the OCE contract: every result chunk emits a
`Path: <path>` line (the evaluator extracts those, in order, for Top-1 /
nDCG@10 scoring).

Usage:
  python3 semble-oce-adapter.py --port 8986 --tmpdir /tmp/adapter-repo \
      [--rerank auto|off|on] [--model hf-or-path] [--top-k 20] [--bin BIN]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class McpProcess:
    """JSON-RPC client for one semble_rs mcp subprocess."""

    def __init__(self, bin_path: str, workdir: str, rerank: str, model: str | None):
        # No --path on purpose: with it, the server prewarms an index of the
        # (still empty) workdir at startup and keeps serving that empty index
        # after files arrive - the cached stamp covers only the root dir.
        # Passing `repo` per search call builds the index after upload.
        args = [bin_path, "mcp", "--rerank", rerank]
        if model:
            args += ["--model", model]
        self.workdir = workdir
        self.proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
        )
        self.lock = threading.Lock()
        self.next_id = 0
        # initialize handshake
        resp = self.call(
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}},
            notify_initialized=True,
        )
        assert "result" in resp, resp

    def call(self, method: str, params: dict, notify_initialized: bool = False) -> dict:
        with self.lock:
            self.next_id += 1
            request = {"jsonrpc": "2.0", "id": self.next_id, "method": method}
            if params is not None:
                request["params"] = params
            self.proc.stdin.write(json.dumps(request) + "\n")
            self.proc.stdin.flush()
            if notify_initialized:
                self.proc.stdin.write(
                    json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
                    + "\n"
                )
                self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("semble_rs mcp closed stdout")
            return json.loads(line)

    def search(self, query: str, top_k: int) -> dict:
        resp = self.call(
            "tools/call",
            {
                "name": "search",
                "arguments": {
                    "query": query,
                    "top_k": top_k,
                    "output": "full",
                    "repo": self.workdir,
                    "refresh": True,
                },
            },
        )
        result = resp.get("result", {})
        structured = result.get("structuredContent")
        if structured is None:
            # 2024-11-05 fallback: parse the text block
            text = result["content"][0]["text"]
            structured = json.loads(text)
        return structured


def make_handler(state: dict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[adapter] {fmt % args}", flush=True)

        def _json(self, code: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authed(self) -> bool:
            expected = os.environ.get("API_KEY")
            if not expected:
                return True
            header = self.headers.get("Authorization", "")
            return header == f"Bearer {expected}"

        def do_POST(self):
            if not self._authed():
                self._json(401, {"error": "unauthorized"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/batch-upload":
                names = []
                workdir: Path = state["workdir"]
                for blob in payload.get("blobs", []):
                    rel = blob["path"].replace("\\", "/").lstrip("/")
                    dest = (workdir / rel).resolve()
                    if not str(dest).startswith(str(workdir.resolve())):
                        names.append("")  # path traversal: never admit
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(blob["content"], encoding="utf-8")
                    names.append(
                        hashlib.sha256(
                            f"{blob['path']}{blob['content']}".encode("utf-8")
                        ).hexdigest()
                    )
                self._json(200, {"blob_names": names})
            elif self.path == "/agents/blob-status":
                # Files are on disk; semble indexes lazily at first search and
                # states freshness per response, so nothing is ever "pending".
                self._json(
                    200,
                    {
                        "indexed_blob_names": [],
                        "nonindexed_blob_names": [],
                        "unknown_blob_names": [],
                        "error_blob_names": [],
                    },
                )
            elif self.path == "/find-missing":
                self._json(
                    200,
                    {"unknown_memory_names": [], "nonindexed_blob_names": []},
                )
            elif self.path == "/agents/codebase-retrieval":
                request = payload.get("information_request", "")
                try:
                    structured = state["mcp"].search(
                        request, state["top_k"]
                    )
                except Exception as e:  # noqa: BLE001
                    self._json(500, {"error": str(e)})
                    return
                lines = []
                for item in structured.get("results", []):
                    chunk = item.get("chunk", {})
                    path = chunk.get("file_path", "")
                    start = chunk.get("start_line", 0)
                    end = chunk.get("end_line", 0)
                    score = item.get("score", 0.0)
                    # The evaluator takes the ENTIRE rest of the Path: line as
                    # the path (line[6:].strip()) and compares it with ==, so
                    # metadata must ride on a separate line.
                    lines.append(f"Path: {path}")
                    lines.append(f"Lines: {start}-{end}  Score: {score:.3f}")
                    content = chunk.get("content", "")
                    lines.append("```")
                    lines.append(content.rstrip())
                    lines.append("```")
                    lines.append("")
                if structured.get("rerank"):
                    info = structured["rerank"]
                    lines.append(
                        f"[rerank: {info.get('model')} pool={info.get('pool')} "
                        f"{info.get('elapsed_ms')}ms]"
                    )
                self._json(200, {"formatted_retrieval": "\n".join(lines)})
            else:
                self._json(404, {"error": f"unknown path {self.path}"})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8986)
    parser.add_argument("--tmpdir", required=True)
    parser.add_argument("--rerank", default="auto")
    parser.add_argument("--model", default=None)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--bin", default="/Users/wxy/code/codesearch/semble_rs/target/release/semble_rs")
    args = parser.parse_args()

    workdir = Path(args.tmpdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    mcp = McpProcess(args.bin, str(workdir), args.rerank, args.model)
    state = {"workdir": workdir, "mcp": mcp, "top_k": args.top_k}
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    print(f"[adapter] listening on 127.0.0.1:{args.port} workdir={workdir}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
