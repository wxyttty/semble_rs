"""Validate ONNX path == ST path for LateOn-Code-edge rerank (20 sampled queries)."""
import json, math, statistics, time, numpy as np, torch
import onnxruntime as ort
from transformers import AutoTokenizer
from sentence_transformers import MultiVectorEncoder

tasks = [json.loads(l) for l in open("/tmp/sampled100_q.jsonl") if l.strip()][:20]
golds = json.load(open("/tmp/sampled100_golds.json"))
cands = json.load(open("/tmp/rs_cands30.json"))[:20]
QPREFIX, DPREFIX = "[Q] ", "[D] "

st = MultiVectorEncoder("lightonai/LateOn-Code-edge")
sess = ort.InferenceSession("/tmp/lateon_edge.onnx", providers=["CPUExecutionProvider"])
tok = st.tokenizer

def ort_encode(texts, prefix, max_len):
    enc = tok([prefix + t for t in texts], padding=True, truncation=True,
              max_length=max_len, return_tensors="np")
    out = sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64),
                          "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
    return out  # [B, L, D]

def maxsim_rank(qtext, docs):
    q = ort_encode([qtext], QPREFIX, 256)[0]          # [Lq, D]
    d = ort_encode(docs, DPREFIX, 2048)               # [B, Ld, D]
    scores = []
    for j in range(d.shape[0]):
        s = q @ d[j].T                                 # [Lq, Ld]
        scores.append(s.max(axis=1).sum())
    order = sorted(range(len(docs)), key=lambda j: -scores[j])
    return order

def st_maxsim_rank(st_model, qtext, docs):
    q = st_model.encode_query(qtext)
    d = st_model.encode_document(docs)
    qn = np.asarray(q.cpu()) if hasattr(q, "cpu") else np.asarray(q)
    S = []
    for dj in d:
        m = np.asarray(dj.cpu()) if hasattr(dj, "cpu") else np.asarray(dj)
        S.append((qn @ m.T).max(axis=1).sum())
    return sorted(range(len(docs)), key=lambda j: -S[j])

def ndcg_at(paths, g, k=10):
    ids = [p.rsplit("/",1)[-1][:-3] for p in paths]
    return 0.0 if g not in ids[:k] else 1.0/math.log2(ids.index(g)+2)

ort_s, st_s, base_s = [], [], []
lat_ort, lat_st = [], []
for i, item in enumerate(cands):
    text, gold = tasks[i]["text"], golds[i]
    docs = [c["content"] for c in item["cands"]]
    paths = [c["path"] for c in item["cands"]]
    def nd(paths): return ndcg_at(paths, gold)
    base_s.append(nd(paths))
    t1=time.time(); o = maxsim_rank(text, docs); lat_ort.append(time.time()-t1)
    t2=time.time(); s = st_maxsim_rank(st, text, docs); lat_st.append(time.time()-t2)
    ort_s.append(nd([paths[j] for j in o]))
    st_s.append(nd([paths[j] for j in s]))

mo, ms = statistics.mean(ort_s), statistics.mean(st_s)
agree = sum(1 for a,b in zip(ort_s, st_s) if abs(a-b) < 1e-9)
print(f"ORT  path NDCG@10 = {mo:.4f} | avg latency {statistics.mean(lat_ort)*1000:.0f}ms")
print(f"ST   path NDCG@10 = {ms:.4f} | avg latency {statistics.mean(lat_st)*1000:.0f}ms")
print(f"identical NDCG rows: {agree}/20")
print(f"baseline rs ordering = {statistics.mean(base_s):.4f}")
