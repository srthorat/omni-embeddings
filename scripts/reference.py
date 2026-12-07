"""Reference vectors from sentence-transformers (PyTorch), to check the Rust server against.

  python scripts/reference.py intfloat/multilingual-e5-small tests/reference-e5-small.json
"""
import json, sys
from sentence_transformers import SentenceTransformer

model_id, out = sys.argv[1], sys.argv[2]
PREFIX = {"query": "query: ", "passage": "passage: "} if "e5" in model_id.lower() else {"query": "", "passage": ""}
CASES = [
    ("query", "What are the opening hours of the solar service desk?"),
    ("passage", "Waaree Solar Systems installs rooftop solar panels for homes and offices across India."),
    ("query", "क्या आप बैटरी पॉड्स भी लगाते हैं?"),
    ("passage", "हमारी कंपनी घरों और दफ्तरों में सोलर पैनल लगाती है और रखरखाव की सेवा भी देती है।"),
    ("query", "உங்கள் சேவை நேரம் என்ன?"),
    ("passage", "మా కంపెనీ ఇళ్లలో సోలార్ ప్యానెల్స్ ఏర్పాటు చేస్తుంది."),
    ("passage", "short"),
    ("passage", "A longer passage. " * 120),
]
model = SentenceTransformer(model_id, device="cpu")
texts = [PREFIX[k] + t for k, t in CASES]
vecs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
json.dump({"model": model_id, "cases": [{"kind": k, "text": t, "vector": v.tolist()} for (k, t), v in zip(CASES, vecs)]}, open(out, "w"))
print("wrote", out, len(CASES), "cases, dim", vecs.shape[1])
