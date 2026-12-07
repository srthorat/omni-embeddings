# Architecture

```
client ──HTTP──▶ routes (auth, body/concurrency limits, validation)
                    │
                  Engine (input checks, timeout → 504, shape = normalise)
                    │
                  Batcher ── cache hit ───────────────▶ answer
                    │   └─ same text already running ─▶ wait for that result
                    │
                    ▼  bounded queue (full → 503); a text starts when the model is free, texts queued meanwhile go together
                  OnnxBackend: tokenizer → length-sorted padded groups → bge-m3 int8 (ONNX Runtime, CPU) → CLS pooling
                    ▲
        watchdog ───┘ polls `ready()`; if the backend has failed, shuts the server down with exit code 1
```

- **routes.rs** — `/v1/embeddings`, `/embed`, `/models`, `/health`; bearer auth, 8 MB body limit, concurrency limit.
- **engine.rs** — validates the request, asks the batcher for every text, normalises, applies the request timeout.
- **batcher.rs** — bounded queue (`try_send`, so overload is an immediate 503), cache, in-flight de-duplication. The collector hands work to the model only when the model is free. By default it runs one text at a time, shortest first (a text that has waited `max_starve` goes next regardless): a question overtakes documents still waiting, and a vector never depends on a batch, which matters for int8 because activations are scaled per batch. With `--fast-lane` the backend loads a second copy of the model and the collector gives it the shortest waiting text whenever that text is short enough, so a question runs beside a document instead of after it. With `--batch`, everything queued while the model was busy goes together as one padded batch. A text that is too long fails alone; the rest of its batch is still embedded. The backend call runs in its own spawned task, so a panic there cannot take the batching loop down, and every waiter is always answered. A failed computation is never cached.
- **cache.rs** — W-TinyLFU cache keyed by model and trimmed text. An entry made from a cut text is marked, so a caller who forbade cutting gets 413, not that vector. With `--cache-file` entries are appended to a file (fixed-size records, header naming the exact model file) and loaded at start-up; a foreign or damaged file is ignored, a half-written last record is dropped, and the file is rewritten from the cache when it has grown to twice the capacity.
- **onnx.rs** — loads the model, checks input/output names, runs a self-test, groups texts, runs ONNX Runtime inside `catch_unwind`, validates output shape and finiteness. After a caught panic the backend is marked failed and refuses further work.
- **download.rs** — pinned Hugging Face revision, SHA-256 per file, retries, `.part` files.
- **model.rs / error.rs / backend.rs** — model facts, the error type and its HTTP mapping, the backend trait (the mock in the tests implements it).

Leading and trailing whitespace is removed from every text before tokenising; otherwise the tokenizer adds a stray `▁` token and the vector drifts from the reference.

## Not built

- Other models, image input, GPU, a remote/TEI backend (removed on purpose: one model, no fallback).
- Ragged (unpadded) batching.
