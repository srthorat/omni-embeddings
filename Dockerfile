# Build:  docker build -t omni-embeddings .
# Run:    docker run -p 8000:8000 -e MODEL_ID=intfloat/multilingual-e5-base -e OMNI_API_KEY=change-me -v omni-models:/models omni-embeddings
# The model is downloaded to /models on first start (mount a volume to keep it).
FROM rust:1-bookworm AS builder
WORKDIR /usr/src/omni-embeddings
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release

FROM gcr.io/distroless/cc-debian12
COPY --from=builder /usr/src/omni-embeddings/target/release/omni-embeddings /usr/local/bin/omni-embeddings
ENV PORT=8000 HOST=0.0.0.0 OMNI_CACHE_DIR=/models
EXPOSE 8000
ENTRYPOINT ["omni-embeddings"]
