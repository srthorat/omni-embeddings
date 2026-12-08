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
- **batcher.rs** — cache lookup, then concurrent requests for the same new text are joined into one computation, then (unless the queue is already full, which is an immediate 503) the text is tokenized before it is queued: a text that is too long is refused at once (413) instead of after waiting for the model, the model's thread never tokenizes, and the queue is ordered by token count. Short texts are tokenized in place; long ones in the background, a few at a time. The collector keeps the whole list of waiting texts, up to `queue_depth`, so a question is seen at once however many documents are waiting; when the list is full it stops receiving and the channel behind it fills, so at most twice `queue_depth` texts wait. It hands work to the model only when a lane is free: questions ahead of documents; questions in the order they arrived, so none is overtaken again and again under load; documents shortest first (a text that has waited `max_starve` goes next regardless); with several threads, waiting texts of the same kind go as one batch, never questions with documents. A text whose callers have all timed out or disconnected is skipped, so an overloaded server does not spend its time on answers nobody will read. A panic in the backend call becomes an error for the callers of that group; a failed computation is never cached. With `--fast-lanes` short texts run beside the main lane on extra copies of the model. With `--batch`, everything waiting goes together as one padded batch.
- **cache.rs** — W-TinyLFU cache keyed by model and trimmed text. An entry made from a cut text is marked, so a caller who forbade cutting gets 413, not that vector. With `--cache-file` entries are appended to a file (fixed-size records, header naming the exact model file) and loaded at start-up; a foreign or damaged file is ignored, a half-written last record is dropped, and the file is rewritten from the cache when it has grown to twice the capacity.
- **onnx.rs** — loads the model, checks input/output names, runs a self-test, groups texts, runs ONNX Runtime inside `catch_unwind`, validates output shape and finiteness. After a caught panic the backend is marked failed and refuses further work.
- **trim.rs** — rewrites the model in memory at load so the last layer computes the first token only (the one the vector is taken from). Two connections change; the weights and every other layer are the file's. If the file is not laid out as expected the model runs as it is, with a warning. `--full-last-layer` turns it off. The cache file is tied to the setting, so vectors from one never answer for the other.
- **download.rs** — pinned Hugging Face revision, SHA-256 per file, retries, `.part` files.
- **model.rs / error.rs / backend.rs** — model facts, the error type and its HTTP mapping, the backend trait (the mock in the tests implements it).

Leading and trailing whitespace is removed from every text before tokenising; otherwise the tokenizer adds a stray `▁` token and the vector drifts from the reference.

## Not built

- Other models, image input, GPU, a remote/TEI backend (removed on purpose: one model, no fallback).
- Ragged (unpadded) batching.
