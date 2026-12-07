//! Omni-Embeddings: an embedding server that runs encoder models (multilingual-e5, bge-m3, BERT-family) inside the process
//! with candle, or fronts a TEI-compatible server. Adds a result cache, request batching, input validation and an
//! OpenAI-compatible and a TEI-compatible HTTP API.

pub mod backend;
pub mod batcher;
pub mod cache;
pub mod download;
pub mod engine;
pub mod error;
pub mod model;
pub mod native;
pub mod remote;
pub mod routes;

pub use engine::{Engine, EngineConfig};
pub use error::EmbedError;
pub use model::{InputKind, ModelSpec, Pooling};
