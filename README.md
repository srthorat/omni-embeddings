# Omni-Embeddings

A multilingual embedding server written in Rust. It runs **one model, in the process**: [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3), int8-quantised, on ONNX Runtime (CPU). 1024-dimension vectors, 8192-token context, 100+ languages including Hindi, Tamil, Telugu, Bengali and Marathi. It adds a result cache, request batching, input validation, back-pressure, and OpenAI- and TEI-compatible HTTP APIs.

There is no other model and no fallback backend: the server either runs bge-m3 correctly or says why it cannot.

## Quick start

```bash
cargo build --release
./target/release/omni-embeddings --port 8000
# first start downloads the pinned model (568 MB) into ./models/bge-m3-int8 and verifies its SHA-256
```

```bash
curl localhost:8000/v1/embeddings -H 'content-type: application/json' \
  -d '{"input":["क्या आप बैटरी पॉड्स भी लगाते हैं?"]}'

curl localhost:8000/embed -H 'content-type: application/json' \
  -d '{"inputs":["Rooftop solar for homes"],"normalize":true}'
```

bge-m3 uses no query/passage prefixes. `input_type` is accepted (`query` or `passage`) so callers written for other models keep working, but it changes nothing.

## Measured

4-core VM, 4 threads, release build, every text unique (the cache never answers). `scripts/bench.py` reproduces these.

| | |
|---|---|
| Query, one at a time | 30 ms median |
| Queries, 4 at a time | 43 /s |
| Passages (~90 words) | 8.9 /s |
| Cached repeat (whole HTTP round trip) | 0.7 ms |
| Memory | ~1.5 GB resident |
| Binary | 34 MB (the model file is separate, 568 MB) |

### One core, against Hugging Face TEI 1.10 running the same int8 file

One CPU core (Docker on an Apple M1 Pro, container pinned to one core), every text unique unless stated. Two rounds each.

| | Omni-Embeddings | TEI 1.10 |
|---|---|---|
| New query, one at a time (median) | 51–58 ms | 50–53 ms |
| New queries, 4 callers at once | 19 /s | 19–21 /s |
| New passages (~90 words), batches of 24 | 2.4 /s | 2.6 /s |
| A question asked while a bulk indexing job is running (median / p95) | 0.28 s / 0.31 s | 3.1–3.7 s / 3.4–4.2 s |
| The same, with `--fast-lane` (1.8 GB of memory) | 0.07 s / 0.09 s | |
| Passages indexed meanwhile | 2.1 /s (1.9 /s with `--fast-lane`) | 2.0–2.4 /s |
| The same query again | 1.6–2.1 ms | 36 ms |
| The same texts again after a restart (with `--cache-file`) | 1.7 ms a query | recomputed |
| Memory | 1.2–1.5 GB (1.8 GB with `--fast-lane`) | 10.1 GB |
| Start-up to ready | 2–3 s | about 14 min |

For a text neither server has seen, both run the same model file on ONNX Runtime and take the same time (about 52 ms inside either server). Omni is ahead where it does less work or orders it better: repeated text (cache), restarts (cache file), and questions that arrive while documents are being indexed (one text at a time, shortest first, where TEI serves padded batches in arrival order; with `--fast-lane` the question runs beside the document on a second copy of the model, whose thread has priority). Vectors from the two servers differ slightly (cosine about 0.99) because they bundle different ONNX Runtime versions; index and query with the same server.

### Four cores, against TEI 1.10 running the same int8 file

Defaults on both sides, container pinned to 4 cores (Docker on an Apple M1 Pro), five alternating rounds, every text unique unless stated.

| | Omni-Embeddings | TEI 1.10 |
|---|---|---|
| New query, one at a time (median) | 24.1 ms | 26.3 ms |
| New queries, 4 callers at once | 48.2 /s | 45.1 /s |
| New queries, 16 callers at once | 53.3 /s | 51.7 /s |
| New passages (~90 words), batches of 24 | 8.4 /s | 9.3 /s |
| A question asked while a bulk indexing job is running (median) | 64–108 ms | 764–802 ms |
| The same query again | 2.0 ms | 19.2 ms |
| Memory | 1.3 GB | 10.5 GB |

With several threads the runtime's worker threads are kept awake between the steps of an inference (`--no-spin` turns that off), and questions that are waiting together run as one batch. Bulk indexing is about 10% behind TEI here: a passage takes about 114 ms in this server's ONNX Runtime build and about 107 ms in TEI's; the server itself adds nothing measurable (0.03 ms between one passage and the next).

Quality, on a 60-question Waaree Solar knowledge-base set including Hindi and Hinglish: top-1 70%, top-3 95%, top-5 98%. Against the fp32 PyTorch reference, int8 vectors have cosine ≥ 0.98.

## Options

| Flag / env | Default | |
|---|---|---|
| `--model-dir` / `MODEL_DIR` | `./models/bge-m3-int8` | where the model files live |
| `--offline` / `OMNI_OFFLINE` | off | never download; fail at start-up if a file is missing |
| `--host` / `HOST`, `--port` / `PORT` | `127.0.0.1`, `8000` | binds loopback by default |
| `--api-key` / `OMNI_API_KEY` | none | bearer token required on every route except `/health` |
| `--threads` / `OMNI_THREADS` | all cores | ONNX Runtime threads |
| `--no-spin` / `OMNI_NO_SPIN` | off | let the runtime's worker threads sleep between the steps of an inference: less CPU while embedding, but with several threads a text takes about half as long again |
| `--fast-lanes` / `OMNI_FAST_LANES` | 0 | extra copies of the model for short texts, one thread each (about 0.65 GB apiece): with several cores, questions that arrive together run side by side |
| `--max-batch-tokens` / `MAX_BATCH_TOKENS` | 8192 | most padded tokens run through the model at once |
| `--max-batch-size` / `MAX_BATCH_SIZE` | 64 | most texts in one batch |
| `--batch` / `OMNI_BATCH` | off | off: texts run one at a time, shortest first, so a question is not kept behind a long document and a vector never depends on what it was batched with. on: texts waiting together run as one padded batch (may help with many cores) |
| `--max-starve-ms` / `OMNI_MAX_STARVE_MS` | 10000 | without `--batch`: a text that has waited this long goes next whatever its length |
| `--max-wait-ms` / `OMNI_MAX_WAIT_MS` | 0 | with `--batch`: extra wait for more texts before a batch starts |
| `--fast-lane` / `OMNI_FAST_LANE` | off | load a second copy of the model for short texts, so a question runs beside a long document instead of waiting for it. About 0.6 GB more memory. Not used with `--batch` |
| `--short-tokens` / `OMNI_SHORT_TOKENS` | 64 | texts up to this many tokens count as questions: they may use a fast lane and are grouped with each other |
| `--group-questions` / `OMNI_GROUP_QUESTIONS` | 32 with several threads, 1 with one | most waiting questions to run as one batch. With several threads a batch uses them better. 1 keeps every vector independent of what it was queued with |
| `--group-documents` / `OMNI_GROUP_DOCUMENTS` | 8 with several threads and a fast lane, else 1 | most waiting documents to run as one batch. At 1, a question never waits for more than one document |
| `--queue-depth` / `OMNI_QUEUE_DEPTH` | 1024 | texts allowed to wait for the model (up to twice this during a burst); more are refused with 503 + `Retry-After` |
| `--request-timeout-secs` | 120 | slower requests get 504 |
| `--shutdown-grace-secs` | 20 | time running requests get to finish on shutdown |
| `--cache-size` / `OMNI_CACHE_SIZE` | 100000 | cached results (about 4 KB each) |
| `--cache-ttl-secs` / `OMNI_CACHE_TTL_SECS` | 0 | seconds an unused result is kept. 0: until the cache is full |
| `--cache-file` / `OMNI_CACHE_FILE` | none | keep cached results in this file, so a restart or a re-index of unchanged text costs nothing |
| `--warm-file` / `OMNI_WARM_FILE` | none | text file, one text per line (common questions), embedded at start-up |
| `--cache-loose-match` / `OMNI_CACHE_LOOSE_MATCH` | off | cache: texts that differ only in case, spacing or end punctuation share one entry. The answer is the vector of the wording seen first: a close approximation, not exact |
| `--max-inputs` | 256 | inputs per request |

## API

- `POST /v1/embeddings` — OpenAI shape. `dimensions`, if given, must be 1024 (bge-m3 is not Matryoshka-trained). `encoding_format` is `float` (default) or `base64` (the vector's little-endian f32 bytes, about a third of the size and the fastest to produce and parse). Extra: `truncate`.
- `POST /embed` — TEI shape: `inputs`, `normalize` (default true), `truncate`.
- `GET /models`, `GET /v1/models` — the model served.
- `GET /health` — 200 `ready`, or 503 with the reason.

A text longer than 8192 tokens is a **413** unless `truncate` is true. The message names which input of the request it was; other requests batched with it are not affected.

The cache is keyed by the text without surrounding whitespace. It answers only an identical text: a reworded question is a new computation.

| Status | Meaning |
|---|---|
| 400 | bad request (non-string or empty input, too many inputs, unsupported `dimensions`, unknown `input_type`) |
| 401 | bad key |
| 404 | wrong model name |
| 413 | text too long |
| 500 | the model failed on this request |
| 503 | not ready, or the queue is full (`Retry-After` is set) |
| 504 | the request took longer than the timeout |

A failure never returns a made-up vector and is never cached.

## Failure handling

- **Startup**: model files are pinned to one revision and verified by SHA-256 (downloads retry, go to a `.part` file first, and a corrupt file is refused, never used). A self-test embedding runs before the port opens; if it fails the process exits non-zero.
- **A panic in the model run** is caught. The request gets a 500, every other request waiting on the same text is answered, and the server marks itself failed: `/health` turns 503 and the process shuts down gracefully and exits 1, so a supervisor starts a clean one. Run it with `--restart unless-stopped`, ECS, or systemd.
- **Overload**: a bounded queue refuses new work with 503 + `Retry-After` instead of growing without limit.
- **Slow requests** get 504; nobody waits forever.
- **SIGTERM / Ctrl-C**: stops accepting, lets running requests finish (up to the grace period), exits 0.
- Production code denies `unwrap`, `expect` and `panic!` (clippy).

## Tests

```bash
cargo test            # API, cache, batching, crash handling, downloads: no model needed
cargo clippy --all-targets

# with the real model (needs models/bge-m3-int8)
OMNI_TEST_MODEL_DIR=models/bge-m3-int8 cargo test --release --test onnx_test -- --ignored --test-threads=1
```

The reference vectors in `tests/` come from `scripts/reference.py` (PyTorch fp32) and `scripts/reference_onnx.py` (Python onnxruntime on the same int8 file).

License: Apache-2.0
