"""Export LateOn-Code-edge (transformer+dense) to ONNX and verify parity."""
import torch, time, json
from sentence_transformers import MultiVectorEncoder

st = MultiVectorEncoder("lightonai/LateOn-Code-edge")
transformer = st[0]
dense = st[1]
# 找到底层 torch 模型
core = getattr(transformer, "auto_model", None) or getattr(transformer, "_modules", {}).get("0")
print("core:", type(core).__name__)

class Encoder(torch.nn.Module):
    def __init__(self, core, dense):
        super().__init__()
        self.core, self.dense = core, dense
    def forward(self, input_ids, attention_mask):
        out = self.core(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return self.dense(h)

core = core.to("cpu")
linear = getattr(dense, "linear", None) or dense
linear = linear.to("cpu")
enc = Encoder(core, linear).eval()
tok = st.tokenizer
sample = tok(["read file contents"], padding=True, truncation=True,
             max_length=256, return_tensors="pt")

with torch.no_grad():
    ref = enc(sample["input_ids"], sample["attention_mask"])
print("ref shape:", tuple(ref.shape))

torch.onnx.export(
    enc,
    (sample["input_ids"], sample["attention_mask"]),
    "/tmp/lateon_edge.onnx",
    input_names=["input_ids", "attention_mask"],
    output_names=["embeddings"],
    dynamic_axes={
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "embeddings": {0: "batch", 1: "seq"},
    },
    opset_version=17,
    do_constant_folding=True,
    dynamo=False,
)
print("exported", flush=True)

# 数值一致性验证
import onnxruntime as ort
sess = ort.InferenceSession("/tmp/lateon_edge.onnx", providers=["CPUExecutionProvider"])
out = sess.run(None, {
    "input_ids": sample["input_ids"].numpy(),
    "attention_mask": sample["attention_mask"].numpy(),
})[0]
import numpy as np
diff = np.abs(out - ref.detach().numpy()).max()
cos = float((np.abs(out*ref.detach().numpy())).max())
print(f"max abs diff: {diff:.2e}")
print(f"parity: {'OK' if diff < 1e-3 else 'MISMATCH'}")
