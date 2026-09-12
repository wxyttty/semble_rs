#!/bin/bash
set -u
ROOT=/Users/wxy/code/ft-sprint-training
PY="$ROOT/.venv/bin/python"
LOG="$ROOT/logs/exp-final3.log"
cd "$ROOT"
$PY scripts/train_stage2_v2.py \
    --model models/ctl-tokenlearn \
    --pairs data/pairs_neg.jsonl data/cosqa_pairs.jsonl data/zh_code_pairs_v2.jsonl \
    --upsample "cosqa=3,mnn-item=3,mnn-desc=3" \
    --out models/v9-8ep --epochs 8 --batch-size 256 --lr 3e-4 --seed 23 --device mps >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] v9-8ep train rc=$?" >> "$LOG"
$PY scripts/eval_cosqa_dense.py models/v9-8ep --out logs/eval-v9-8ep.json >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] v9-8ep eval rc=$? EXP-FINAL3 COMPLETE" >> "$LOG"
