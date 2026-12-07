# Architecture

```
client ──HTTP──▶ routes (auth, body/concurrency limits, validation)
                    │
                  Engine (input checks, timeout → 504, shape = normalise)
                    │
                  Batcher ── cache hit ───────────────▶ answer
                    │   └─ same text already running ─▶ wait for that result
                    │
                    ▼  bounded queue (full → 503); texts arriving within `max_wait` are grouped
                  OnnxBackend: tokenizer → length-sorted padded groups → bge-m3 int8 (ONNX Runtime, CPU) → CLS pooling
                    ▲
        watchdog ───┘ polls `ready()`; if the backend has failed, shuts the server down with exit code 1
```

- **routes.rs** — `/v1/embeddings`, `/embed`, `/models`, `/health`; bearer auth, 8 MB body limit, concurrency limit.
- **engine.rs** — validates the request, asks the batcher for every text, normalises, applies the request timeout.
- **batcher.rs** — bounded queue (`try_send`, so overload is an immediate 503), cache, in-flight de-duplication. The backend call runs in its own spawned task, so a panic there cannot take the batching loop down, and every waiter is always answered. A failed computation is never cached.
- **onnx.rs** — loads the model, checks input/output names, runs a self-test, groups texts, runs ONNX Runtime inside `catch_unwind`, validates output shape and finiteness. After a caught panic the backend is marked failed and refuses further work.
- **download.rs** — pinned Hugging Face revision, SHA-256 per file, retries, `.part` files.
- **model.rs / error.rs / backend.rs** — model facts, the error type and its HTTP mapping, the backend trait (the mock in the tests implements it).

Leading and trailing whitespace is removed from every text before tokenising; otherwise the tokenizer adds a stray `▁` token and the vector drifts from the reference.

## Not built

- Other models, image input, GPU, a remote/TEI backend (removed on purpose: one model, no fallback).
- Ragged (unpadded) batching.
