use crate::backend::Backend;
use crate::batcher::{BatchConfig, Batcher};
use crate::error::EmbedError;
use crate::model::shape;
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone, Copy)]
pub struct EngineConfig {
    pub max_inputs_per_request: usize,
    pub max_chars_per_input: usize,
    pub max_batch_size: usize,
    pub max_wait: Duration,
    pub queue_depth: usize,
    /// Run texts that wait together as one padded batch instead of one at a time.
    pub batch: bool,
    /// One-at-a-time mode: how long a text may be overtaken by shorter ones.
    pub max_starve: Duration,
    /// Cache: ignore case, spacing and end punctuation when matching.
    pub cache_loose: bool,
    /// Texts of at most this many tokens count as short (questions).
    pub short_tokens: usize,
    /// Most short texts run together as one batch. 1: each alone (a vector then never depends on a batch).
    pub group_short: usize,
    /// Most long texts run together as one batch. 1: each alone.
    pub group_long: usize,
    pub request_timeout: Duration,
    pub cache_capacity: u64,
    pub cache_ttl_secs: u64,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_inputs_per_request: 256,
            max_chars_per_input: 200_000,
            max_batch_size: 64,
            max_wait: Duration::ZERO,
            queue_depth: 1024,
            batch: false,
            max_starve: Duration::from_secs(10),
            cache_loose: false,
            short_tokens: 64,
            group_short: 1,
            group_long: 1,
            request_timeout: Duration::from_secs(120),
            cache_capacity: 100_000,
            cache_ttl_secs: 0,
        }
    }
}

pub struct Output {
    pub vectors: Vec<Vec<f32>>,
    /// Tokens the model read.
    pub tokens: usize,
}

/// Validates a request, runs it through the batcher and shapes the answers.
pub struct Engine {
    pub batcher: Batcher,
    pub cfg: EngineConfig,
}

impl Engine {
    pub fn new(backend: Arc<dyn Backend>, cfg: EngineConfig) -> Self {
        let batch = BatchConfig {
            max_batch_size: cfg.max_batch_size,
            max_wait: cfg.max_wait,
            batch: cfg.batch,
            max_starve: cfg.max_starve,
            cache_loose: cfg.cache_loose,
            short_tokens: cfg.short_tokens,
            group_short: cfg.group_short,
            group_long: cfg.group_long,
            queue_depth: cfg.queue_depth,
            cache_capacity: cfg.cache_capacity,
            cache_ttl_secs: cfg.cache_ttl_secs,
        };
        Self { batcher: Batcher::new(backend, batch), cfg }
    }

    pub fn spec(&self) -> &crate::model::ModelSpec {
        self.batcher.backend.spec()
    }

    /// Can the server serve right now? False if the model failed or the batching task stopped.
    pub async fn ready(&self) -> Result<(), EmbedError> {
        if !self.batcher.is_alive() {
            return Err(EmbedError::Unavailable("the batching task has stopped".into()));
        }
        self.batcher.backend.ready().await
    }

    pub async fn embed(&self, texts: Vec<String>, dimensions: Option<usize>, normalize: bool, truncate: bool) -> Result<Output, EmbedError> {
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
            // a text has at least as many bytes as characters, so the cheap check rules out nearly every text
            if t.len() > self.cfg.max_chars_per_input && t.chars().count() > self.cfg.max_chars_per_input {
                return Err(EmbedError::TooLong(format!("input {i} is longer than {} characters", self.cfg.max_chars_per_input)));
            }
        }
        self.spec().check_dimensions(dimensions)?;
        let work = futures::future::try_join_all(texts.into_iter().enumerate().map(|(i, t)| async move {
            self.batcher.submit(t, truncate).await.map_err(|e| match e {
                EmbedError::TooLong(why) => EmbedError::TooLong(format!("input {i}: {why}")),
                other => other,
            })
        }));
        let results = tokio::time::timeout(self.cfg.request_timeout, work)
            .await
            .map_err(|_| EmbedError::Timeout(self.cfg.request_timeout.as_secs()))??;
        let tokens = results.iter().map(|r| r.tokens).sum();
        let vectors = results.into_iter().map(|r| shape(r.vector.as_ref().clone(), normalize)).collect();
        Ok(Output { vectors, tokens })
    }
}
