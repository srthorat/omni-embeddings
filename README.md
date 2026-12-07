# Omni-Embeddings

An embedding server written in Rust. It **runs the model inside the process** (BERT and XLM-RoBERTa encoders such as multilingual-e5 and bge-m3, using [candle](https://github.com/huggingface/candle)) and adds a result cache, request batching, input validation, and OpenAI- and TEI-compatible HTTP APIs. It can also front a TEI server instead of running the model itself.

Vectors match the PyTorch reference (sentence-transformers): cosine ≥ 0.99999 on English, Hindi, Tamil and Telugu text for the three models tested below.

## Quick start

```bash
cargo build --release
./target/release/omni-embeddings --model-id intfloat/multilingual-e5-base --port 8000
# first start downloads the model from Hugging Face into ./models
```

```bash
curl localhost:8000/v1/embeddings -H 'content-type: application/json' \
  -d '{"model":"intfloat/multilingual-e5-base","input":["क्या आप बैटरी पॉड्स भी लगाते हैं?"],"input_type":"query"}'

curl localhost:8000/embed -H 'content-type: application/json' \
  -d '{"inputs":["Rooftop solar for homes"],"input_type":"passage","normalize":true}'
```

`input_type` (`query` or `passage`, default `passage`) matters for e5: the server adds the `query: ` / `passage: ` prefixes the model was trained with. Use `query` for what a caller asks and `passage` for the documents you index.

## Supported models

| Model | Architecture | Dimensions | Pooling | Notes |
|---|---|---|---|---|
| `intfloat/multilingual-e5-small` | BERT | 384 | mean | ~100 languages incl. Hindi, Bengali, Tamil, Telugu, Marathi, Urdu |
| `intfloat/multilingual-e5-base` | XLM-RoBERTa | 768 | mean | same languages, better quality |
| `BAAI/bge-m3` | XLM-RoBERTa | 1024 | CLS | 8192-token context; weights load from `pytorch_model.bin` |

Any other BERT or XLM-RoBERTa encoder works if you pass `--pooling mean|cls` (and `--query-prefix` / `--passage-prefix` if it uses them). A model the server cannot configure is refused at start-up; it is never served with guessed settings. Other architectures (Gemma-based embedders, NomicBERT, jina-bert, image models) are **not** supported.

## Measured on this code

Release build, 16-core CPU shared with other work (load average 2–3), f32, no MKL. Every text unique, so the cache never answers. `scripts/bench.py` reproduces these.

| Model | Query, one at a time (median / p95) | Queries, 4 at a time | Passages (~90 words), batches of 24 | Cached repeat |
|---|---|---|---|---|
| multilingual-e5-small | 35 ms / 40 ms | 53 /s | 9.2 /s | 0.6 ms |
| multilingual-e5-base | 64 ms / 76 ms | 24 /s | 5.1 /s | 0.7 ms |
| bge-m3 | 165 ms / 179 ms | 9.7 /s | 1.6 /s | 0.8 ms |

"Cached repeat" is the whole HTTP round trip for a text already seen. It says nothing about the speed of new text.

## Options

| Flag / env | Default | |
|---|---|---|
| `--model-id` / `MODEL_ID` | required | Hugging Face model id |
| `--model-dir` / `MODEL_DIR` | `<cache>/<id>` | folder with `config.json`, `tokenizer.json`, weights |
| `--model-cache-dir` / `OMNI_CACHE_DIR` | `./models` | where downloads go |
| `--host` / `HOST`, `--port` / `PORT` | `127.0.0.1`, `8000` | binds loopback by default |
| `--api-key` / `OMNI_API_KEY` | none | bearer token required on every route except `/health` |
| `--max-batch-tokens` | 8192 | most padded tokens run through the model at once |
| `--max-batch-size`, `--max-wait-ms` | 64, 3 | how texts arriving together are grouped |
| `--workers` | 1 | batches computed at once |
| `--cache-size` | 100000 | cached results |
| `--max-inputs` | 256 | inputs per request |
| `--mode remote --backend-url URL --remote-dimension N` | native | forward to a TEI `/embed` server instead |

## API

- `POST /v1/embeddings` — OpenAI shape. Extras: `input_type`, `truncate`. `dimensions` must be the model's size (these models are not Matryoshka-trained, so no smaller sizes).
- `POST /embed` — TEI shape: `inputs`, `normalize` (default true), `truncate`, plus `input_type`.
- `GET /models`, `GET /v1/models` — the model actually served.
- `GET /health` — 200 `ready`, or 503 `unavailable` with the reason. In remote mode it probes the backend.

A text longer than the model's context is a **413** unless `truncate` is true. Errors: 400 bad request (non-string input, empty input, too many inputs, unsupported `dimensions`, unknown `input_type`), 401 bad key, 404 wrong model, 413 too long, 502 the backend or model failed, 503 not ready. A failure never returns a made-up vector and is never cached.

## How it works, and what it does not do

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). In short: the model's own tokenizer; texts sorted by length and padded only within small groups; one in-process model; a W-TinyLFU cache keyed by model, input type, truncation and text; identical concurrent requests share one computation.

Not built: GPU, quantisation, MKL, unpadded ("ragged") batching, image input, other architectures.

## Tests

```bash
cargo test                                   # API, cache, batching, validation, remote backend (no model needed)

# model parity against PyTorch (needs the model files and a reference file)
python scripts/reference.py intfloat/multilingual-e5-small tests/reference-e5-small.json
OMNI_TEST_MODEL_ID=intfloat/multilingual-e5-small OMNI_TEST_MODEL_DIR=models/intfloat--multilingual-e5-small \
OMNI_TEST_REFERENCE=tests/reference-e5-small.json cargo test --release --test native_parity
```

The parity tests do nothing when the `OMNI_TEST_*` variables are unset, so a plain `cargo test` does not need the weights.

License: Apache-2.0
