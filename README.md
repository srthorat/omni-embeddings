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

Quality, on a 60-question Waaree Solar knowledge-base set including Hindi and Hinglish: top-1 70%, top-3 95%, top-5 98%. Against the fp32 PyTorch reference, int8 vectors have cosine ≥ 0.98.

## Options

| Flag / env | Default | |
|---|---|---|
| `--model-dir` / `MODEL_DIR` | `./models/bge-m3-int8` | where the model files live |
| `--offline` / `OMNI_OFFLINE` | off | never download; fail at start-up if a file is missing |
| `--host` / `HOST`, `--port` / `PORT` | `127.0.0.1`, `8000` | binds loopback by default |
| `--api-key` / `OMNI_API_KEY` | none | bearer token required on every route except `/health` |
| `--threads` / `OMNI_THREADS` | all cores | ONNX Runtime threads |
| `--max-batch-tokens` / `MAX_BATCH_TOKENS` | 8192 | most padded tokens run through the model at once |
| `--max-batch-size`, `--max-wait-ms` | 64, 3 | how texts arriving together are grouped |
| `--queue-depth` / `OMNI_QUEUE_DEPTH` | 1024 | texts allowed to wait; more are refused with 503 |
| `--workers` / `OMNI_WORKERS` | 1 | batches computed at once |
| `--request-timeout-secs` | 120 | slower requests get 504 |
| `--shutdown-grace-secs` | 20 | time running requests get to finish on shutdown |
| `--cache-size` / `OMNI_CACHE_SIZE` | 100000 | cached results |
| `--max-inputs` | 256 | inputs per request |

## API

- `POST /v1/embeddings` — OpenAI shape. `dimensions`, if given, must be 1024 (bge-m3 is not Matryoshka-trained). Extra: `truncate`.
- `POST /embed` — TEI shape: `inputs`, `normalize` (default true), `truncate`.
- `GET /models`, `GET /v1/models` — the model served.
- `GET /health` — 200 `ready`, or 503 with the reason.

A text longer than 8192 tokens is a **413** unless `truncate` is true.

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
