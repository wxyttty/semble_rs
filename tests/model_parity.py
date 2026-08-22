#!/usr/bin/env python3
"""Compare Rust Model2Vec vectors with the official Python implementation.

Run after building the release binary:

    python tests/model_parity.py

The check intentionally includes a Chinese/English mixed query so tokenizer and
quantized-vocabulary regressions are caught outside English-only examples.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

from model2vec import StaticModel


TEXTS = [
    "How are HTTP requests routed through middleware?",
    "cached index 如何校验 changed files 并 reuse embeddings and BM25",
    "fn search_hybrid(query: &str) -> Vec<SearchResult>",
]
DEFAULT_MODELS = (
    "minishlab/potion-code-16M",
    "minishlab/potion-code-16M-v2",
)


def cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return dot / (left_norm * right_norm)


def rust_vectors(binary: Path, model: str) -> list[list[float]]:
    completed = subprocess.run(
        [str(binary), "encode", "--model", model],
        input="\n".join(TEXTS) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    vectors = json.loads(completed.stdout)
    if not isinstance(vectors, list) or not vectors or not isinstance(vectors[0], list):
        raise AssertionError(f"Rust encode returned an unexpected shape for {model}")
    return vectors


def check_model(binary: Path, model_name: str) -> None:
    python_vectors = StaticModel.from_pretrained(model_name).encode(TEXTS).tolist()
    rust = rust_vectors(binary, model_name)
    if len(rust) != len(python_vectors):
        raise AssertionError(f"{model_name}: row count differs")
    scores = []
    for index, (expected, actual) in enumerate(zip(python_vectors, rust, strict=True)):
        if len(expected) != len(actual):
            raise AssertionError(f"{model_name}: dimension differs at row {index}")
        score = cosine(expected, actual)
        scores.append(score)
        if score < 0.99999:
            raise AssertionError(
                f"{model_name}: Rust/Python cosine={score:.8f} below 0.99999 at row {index}"
            )
    print(f"{model_name}: dim={len(rust[0])} cosine=" + ", ".join(f"{score:.8f}" for score in scores))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    binary = Path(os.environ.get("SEMBLE_RS_BIN", root / "target/release/semble_rs"))
    if not binary.is_file():
        raise SystemExit(f"release binary not found: {binary}; run cargo build --release first")
    configured = os.environ.get("SEMBLE_PARITY_MODELS")
    models = tuple(item.strip() for item in configured.split(",")) if configured else DEFAULT_MODELS
    for model in models:
        if not model:
            continue
        check_model(binary, model)


if __name__ == "__main__":
    main()
