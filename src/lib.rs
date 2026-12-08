//! Omni-Embeddings: a server for BAAI/bge-m3 (int8 ONNX) running in-process on ONNX Runtime, with a result cache,
//! request batching, input validation, crash handling, and OpenAI- and TEI-compatible HTTP APIs.
//!
//! Code outside tests may not `unwrap`, `expect` or `panic!`: every failure is an error value the caller can handle.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

pub mod backend;
pub mod batcher;
pub mod cache;
pub mod download;
pub mod engine;
pub mod error;
pub mod model;
pub mod onnx;
pub mod routes;
pub mod trim;

pub use engine::{Engine, EngineConfig};
pub use error::EmbedError;
pub use model::ModelSpec;
