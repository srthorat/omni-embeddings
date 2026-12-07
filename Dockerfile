# Build:  docker build -t omni-embeddings .
# Run:    docker run --restart unless-stopped -p 8000:8000 -e OMNI_API_KEY=change-me -v omni-models:/models omni-embeddings
# The pinned bge-m3 int8 model (568 MB) is downloaded to /models on first start and checked against its SHA-256;
# mount a volume to keep it. Needs about 1.5 GB of memory. The process exits non-zero if the model fails,
# so run it under a supervisor (--restart unless-stopped, ECS, systemd).
FROM rust:1-trixie AS builder
WORKDIR /usr/src/omni-embeddings
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release

FROM gcr.io/distroless/cc-debian13
COPY --from=builder /usr/src/omni-embeddings/target/release/omni-embeddings /usr/local/bin/omni-embeddings
ENV PORT=8000 HOST=0.0.0.0 MODEL_DIR=/models/bge-m3-int8 OMNI_CACHE_FILE=/models/vector-cache.bin
EXPOSE 8000
ENTRYPOINT ["omni-embeddings"]
