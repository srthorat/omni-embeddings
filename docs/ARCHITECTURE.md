# Architecture

```
client ──HTTP──▶ routes (auth, body/concurrency limits, request validation)
                    │
                  Engine (input checks, dimension check, shape = shorten + normalise)
                    │
                  Batcher ── cache hit ───────────────▶ answer
                    │   └─ same text already running ─▶ wait for that result
                    │
                    ▼  texts that arrive within `max_wait` (default 3 ms), grouped by (input_type, truncate)
                  Backend
                    ├─ NativeBackend: tokenizer → length-sorted padded groups → BERT / XLM-RoBERTa (candle, CPU, f32) → pooling
                    └─ RemoteBackend: POST /embed to a TEI-compatible server (retries, reply validation)
```

## What each part does

- **routes.rs** — `/v1/embeddings` (OpenAI shape), `/embed` (TEI shape), `/models`, `/health`. Optional bearer-token auth (everything but `/health`), 8 MB body limit, concurrency limit. Errors are JSON with a status that says what is wrong (400 bad request, 404 wrong model, 413 too long, 502 backend failed, 503 not ready).
- **engine.rs** — checks the request (non-empty, at most 256 inputs, at most 200,000 characters each, a supported `dimensions`), asks the batcher for every text at once, then shortens and normalises each vector. Backends return raw pooled vectors, so `normalize=false` really returns unnormalised vectors.
- **batcher.rs** — one queue. The cache key covers model, input type, `truncate` and text. Concurrent requests for the same new text share one computation. A failed computation is reported to every waiter and never cached.
- **native.rs** — loads `config.json`, `tokenizer.json` and the weights (`model.safetensors`, sharded safetensors, or `pytorch_model.bin`). `model_type` `bert` and `xlm-roberta` are supported. Texts are tokenised with the model's own tokenizer, sorted by length, and run in groups padded only to the group's longest text (up to `MAX_BATCH_TOKENS` padded tokens). One batch runs at a time by default, because one batch already uses every core.
- **remote.rs** — for when the model runs elsewhere. Validates every reply (count, dimension, finite numbers) and retries.
- **model.rs** — what the server must know about a model: dimension, context, pooling, e5 prefixes. Known families (multilingual-e5, bge-m3) are built in; any other model needs `--pooling` (and prefixes if it uses them). A model whose settings are not known is refused.

## Correctness checks

`scripts/reference.py` makes vectors with sentence-transformers; `tests/native_parity.rs` compares the server's vectors with them (cosine above 0.99999), checks that a batch gives the same vectors as single requests, and checks the too-long behaviour. Run results are in the README.

Leading and trailing whitespace is removed from every text before tokenising. Without that, the Rust tokenizer adds a stray `▁` token for a trailing space and the vector drifts from the reference (cosine 0.978 for `"hello world "`).

## Not built

- Image or other non-text input. Only text encoders are supported.
- Architectures other than BERT and XLM-RoBERTa (no Gemma-based embedders, no NomicBERT, no jina-bert, no gte "new" architecture).
- GPU, quantisation, or MKL/Accelerate builds. Everything runs in f32 on the CPU with candle's default kernels.
- True ragged (unpadded) batching. Length sorting keeps padding small but does not remove it.
