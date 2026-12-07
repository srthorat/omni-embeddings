"""Reference vectors from the same int8 ONNX file, run with Python onnxruntime (CLS pooling, L2-normalised).
Checks that the Rust server (tokenizer, batching, pooling) reproduces another runtime exactly.

  python scripts/reference_onnx.py models/bge-m3-int8 tests/reference-bge-m3-int8.json
"""
import json, sys
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

d, out = sys.argv[1], sys.argv[2]
cases = json.load(open("tests/reference-bge-m3.json"))["cases"]  # same texts as the PyTorch reference
tok = Tokenizer.from_file(f"{d}/tokenizer.json"); tok.no_padding(); tok.enable_truncation(8192)
s = ort.InferenceSession(f"{d}/model_int8.onnx", providers=["CPUExecutionProvider"])
res = []
for c in cases:
    e = tok.encode(c["text"].strip())
    ids = np.array([e.ids], dtype=np.int64); m = np.ones_like(ids)
    v = s.run(None, {"input_ids": ids, "attention_mask": m})[0][0, 0, :]
    res.append({"kind": c["kind"], "text": c["text"], "vector": (v / np.linalg.norm(v)).tolist()})
json.dump({"model": "bge-m3 int8 onnx", "cases": res}, open(out, "w"))
print("wrote", out, len(res), "cases")
