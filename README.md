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

4-core VM, 4 threads, release build, every text unique (the cache never answers), measured on an earlier build. `scripts/bench.py` reproduces these.

| | |
|---|---|
| Query, one at a time | 30 ms median |
| Queries, 4 at a time | 43 /s |
| Passages (~90 words) | 8.9 /s |
| Cached repeat (whole HTTP round trip) | 0.7 ms |
| Memory | ~1.5 GB resident |
| Binary | 34 MB (the model file is separate, 568 MB) |

### One CPU, against Hugging Face TEI 1.10 running the same int8 file

Each server in a container pinned to one CPU of an otherwise idle AWS VM (Intel Xeon Platinum 8275CL, x86-64), defaults on both sides, both given identical texts, every text unique unless stated. Lone questions were sent to the two servers alternately, request by request (300 each, two passes); the other rows are alternating rounds.

| | Omni-Embeddings | TEI 1.10 |
|---|---|---|
| New question, one at a time (median) | 66–67 ms | 71 ms |
| The same, 95th percentile | 82–83 ms | 87–88 ms |
| New questions, 4 callers at once | 13.9–14.2 /s | 13.6–13.7 /s |
| New questions, 16 callers at once | 13.5–13.9 /s | 12.6–12.8 /s |
| The same, 95th-percentile wait | 1.2 s | 1.3 s |
| New passages (~90 words), batches of 24 | 2.5 /s | 2.3 /s |
| A question asked while a bulk indexing job is running (median / p95) | 0.28 s / 0.29 s | 3.4 s / 3.5 s |
| Passages indexed meanwhile | 2.2 /s | 2.2 /s (2.5% more) |
| The same question again | 0.7 ms | 53 ms |
| Memory | 1.3 GB | 9.8 GB |
| Start-up to ready | a few seconds | about 2.5 min |

Both servers run the same model file on ONNX Runtime, and Omni's own code adds about 0.25 ms to a request. It is ahead on new text because it does less arithmetic: the last layer computes only the first token, the one the vector is taken from (`--full-last-layer` turns that off), and texts run one at a time, so nothing is padded to a longer neighbour. It is far ahead where it does no model work at all (a repeated text, a restart with `--cache-file`) and where it orders the work: a question goes ahead of waiting documents, which costs the indexing job about 2.5% of its speed while questions are arriving. Vectors from the two servers differ slightly (cosine about 0.99); index and query with the same server.

Measure on your own machine before quoting these: on a busy laptop (Docker on an Apple M1 Pro) the same comparison showed the new-text rows level, because gaps of a few percent were smaller than the machine's noise. When comparing servers, give both exactly the same texts: one token more or less changes the time of a short question by several percent.

### Four cores, against TEI 1.10 running the same int8 file

The same VM and method, each container pinned to four physical cores, medians of five alternating rounds. The machine was lightly used by others during this run.

| | Omni-Embeddings | TEI 1.10 |
|---|---|---|
| New question, one at a time (median) | 24 ms | 27 ms |
| New questions, 4 callers at once | 40–41 /s | 35–36 /s |
| New questions, 16 callers at once | 46–47 /s | 40–42 /s |
| The same, 95th-percentile wait | 0.36–0.38 s | 0.40–0.43 s |
| New passages (~90 words), batches of 24 | 8.3 /s | 8.4 /s |
| A question asked while a bulk indexing job is running (median) | 52–55 ms | 760–770 ms |
| Passages indexed meanwhile | 8.0–8.1 /s | 8.3–8.4 /s |
| The same question again | 0.9 ms | 20 ms |
| Memory | 1.3 GB | 10.4 GB |

With several threads the runtime's worker threads are kept awake between the steps of an inference (`--no-spin` turns that off), and questions that are waiting together run as one batch. Bulk indexing is level with TEI here, not ahead.

Quality, on a 60-question Waaree Solar knowledge-base set including Hindi and Hinglish: top-1 70%, top-3 95%, top-5 98%. Against the fp32 PyTorch reference, int8 vectors have cosine ≥ 0.98.

### Other models measured (not built in)

Omni serves bge-m3 only. These are timings of the raw model files, taken to decide which other models are worth adding: Python ONNX Runtime 1.23.2 on one CPU of the same VM, the same texts, one run each, with each model's required prefix included. The prefix is why the same question is 13 tokens for bge-m3, 19 for EmbeddingGemma, 21 for nomic-embed-text and 30 for Harrier.

| Model file | Languages | Dimensions | Size | Question, 1 CPU | Passage, 1 CPU |
|---|---|---|---|---|---|
| bge-m3 int8 (the model Omni serves) | 100+ | 1024 | 568 MB | 60 ms | 399 ms |
| EmbeddingGemma 300m, full precision | 100+ | 768 | 1.23 GB | 59 ms | 179 ms |
| EmbeddingGemma 300m, int8 | | | 309 MB | 185 ms | 307 ms |
| EmbeddingGemma 2, full precision | 100+ | 768 | 1.08 GB | 80 ms | 263 ms |
| EmbeddingGemma 2, 4-bit | | | 174 MB | 109 ms | 297 ms |
| EmbeddingGemma 2, int8 | | | 314 MB | 471 ms | 692 ms |
| Harrier OSS v1 270m, full precision | multilingual | 640 | 1.11 GB | 71 ms | 172 ms |
| Harrier OSS v1 270m, 4-bit | | | 206 MB | 91 ms | 188 ms |
| Harrier OSS v1 270m, int8 | | | 344 MB | 341 ms | 448 ms |
| nomic-embed-text-v1, full precision | English | 768 | 548 MB | 64 ms | 198 ms |
| nomic-embed-text-v1, int8 | | | 138 MB | 36 ms | 141 ms |
| nomic-embed-text-v1.5, full precision | English | 768 | 547 MB | 63 ms | 197 ms |
| nomic-embed-text-v1.5, int8 | | | 137 MB | 35 ms | 137 ms |

Files: [onnx-community/embeddinggemma-300m-ONNX](https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX), [onnx-community/embeddinggemma-2-ONNX](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX) (text model only, with its image, video and audio inputs left empty), [onnx-community/harrier-oss-v1-270m-ONNX](https://huggingface.co/onnx-community/harrier-oss-v1-270m-ONNX) (from [microsoft/harrier-oss-v1-270m](https://huggingface.co/microsoft/harrier-oss-v1-270m)), [nomic-ai/nomic-embed-text-v1](https://huggingface.co/nomic-ai/nomic-embed-text-v1) and [nomic-ai/nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5).

- **The Gemma-based models (EmbeddingGemma 300m, EmbeddingGemma 2, Harrier) are only fast at full precision.** Their int8 files are smaller but three to eight times slower on a CPU; the 4-bit files are in between. At full precision they take about as long as bge-m3 int8 for a question (59–80 ms against 60 ms) and about half as long for a passage, and the file is about twice the size.
- **EmbeddingGemma 300m** (Gemma terms of use) and **EmbeddingGemma 2** (Apache-2.0): 768 dimensions that can be shortened to 512, 256 or 128 (Matryoshka), different prefixes for queries and documents. EmbeddingGemma 2 also embeds images, audio and video, which were not tested.
- **Harrier OSS v1 270m** (MIT): 640 dimensions, the vector is the last token's output, and a query carries a one-sentence instruction in front, which is most of its 30 tokens; documents have no prefix.
- **nomic-embed-text v1 and v1.5** (Apache-2.0, 8192-token context, `search_query: ` / `search_document: ` prefixes; v1.5 can be shortened) are the fastest: int8 takes about 35 ms for a question, a little over half of bge-m3's time, and about a third of its time for a passage. They are English models: their model cards list English only, so they are not a replacement for bge-m3 on Hindi, Hinglish or other languages.

For none of these models have memory use or retrieval quality on the question set above been measured.

## Options

| Flag / env | Default | |
|---|---|---|
| `--model-dir` / `MODEL_DIR` | `./models/bge-m3-int8` | where the model files live |
| `--offline` / `OMNI_OFFLINE` | off | never download; fail at start-up if a file is missing |
| `--host` / `HOST`, `--port` / `PORT` | `127.0.0.1`, `8000` | binds loopback by default |
| `--api-key` / `OMNI_API_KEY` | none | bearer token required on every route except `/health` |
| `--threads` / `OMNI_THREADS` | all cores | ONNX Runtime threads |
| `--full-last-layer` / `OMNI_FULL_LAST_LAYER` | off | compute every token in the model's last layer, as the file is written. By default only the first token is computed there, because the vector is that token's output alone: a few percent less work per text. The vector differs very slightly between the two settings (cosine about 0.9995), so index and query with the same one |
| `--no-spin` / `OMNI_NO_SPIN` | off | let the runtime's worker threads sleep between the steps of an inference: less CPU while embedding, but with several threads a text takes about half as long again |
| `--fast-lanes` / `OMNI_FAST_LANES` | 0 | extra copies of the model for short texts, one thread each (about 0.65 GB apiece): with several cores, questions that arrive together run side by side |
| `--max-batch-tokens` / `MAX_BATCH_TOKENS` | 8192 | most padded tokens run through the model at once |
| `--max-batch-size` / `MAX_BATCH_SIZE` | 64 | most texts in one batch |
| `--batch` / `OMNI_BATCH` | off | off: texts run one at a time, questions (in the order they arrived) ahead of documents (shortest first), so a question is not kept behind a long document and a vector never depends on what it was batched with. on: texts waiting together run as one padded batch (may help with many cores) |
| `--max-starve-ms` / `OMNI_MAX_STARVE_MS` | 10000 | without `--batch`: a text that has waited this long goes next, whatever it is. It bounds how long a document can be overtaken by questions and by shorter documents |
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
