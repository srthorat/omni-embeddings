use crate::backend::Backend;
use crate::batcher::{BatchConfig, Batcher};
use crate::error::EmbedError;
use crate::model::{shape, InputKind};
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone, Copy)]
pub struct EngineConfig {
    pub max_inputs_per_request: usize,
    pub max_chars_per_input: usize,
    pub max_batch_size: usize,
    pub max_wait: Duration,
    pub cache_capacity: u64,
    pub cache_ttl_secs: u64,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self { max_inputs_per_request: 256, max_chars_per_input: 200_000, max_batch_size: 64, max_wait: Duration::from_millis(3), cache_capacity: 100_000, cache_ttl_secs: 3600 }
    }
}

pub struct Output {
    pub vectors: Vec<Vec<f32>>,
    /// Tokens the model read (an estimate for a remote backend).
    pub tokens: usize,
}

/// Validates a request, runs it through the batcher and shapes the answers (size, normalisation).
pub struct Engine {
    pub batcher: Batcher,
    pub cfg: EngineConfig,
}

impl Engine {
    pub fn new(backend: Arc<dyn Backend>, cfg: EngineConfig) -> Self {
        let batch = BatchConfig { max_batch_size: cfg.max_batch_size, max_wait: cfg.max_wait, cache_capacity: cfg.cache_capacity, cache_ttl_secs: cfg.cache_ttl_secs };
        Self { batcher: Batcher::new(backend, batch), cfg }
    }

    pub fn spec(&self) -> &crate::model::ModelSpec {
        self.batcher.backend.spec()
    }

    pub async fn embed(&self, texts: Vec<String>, kind: InputKind, dimensions: Option<usize>, normalize: bool, truncate: bool) -> Result<Output, EmbedError> {
        if texts.is_empty() {
            return Err(EmbedError::BadRequest("input is empty".into()));
        }
        if texts.len() > self.cfg.max_inputs_per_request {
            return Err(EmbedError::BadRequest(format!("at most {} inputs per request, got {}", self.cfg.max_inputs_per_request, texts.len())));
        }
        for (i, t) in texts.iter().enumerate() {
            if t.trim().is_empty() {
                return Err(EmbedError::BadRequest(format!("input {i} is empty")));
            }
            if t.chars().count() > self.cfg.max_chars_per_input {
                return Err(EmbedError::TooLong(format!("input {i} is longer than {} characters", self.cfg.max_chars_per_input)));
            }
        }
        let dim = self.spec().check_dimensions(dimensions)?;
        let results = futures::future::try_join_all(texts.into_iter().map(|t| self.batcher.submit(t, kind, truncate))).await?;
        let tokens = results.iter().map(|r| r.tokens).sum();
        let vectors = results.into_iter().map(|r| shape(r.vector.as_ref().clone(), dim, normalize)).collect();
        Ok(Output { vectors, tokens })
    }
}
