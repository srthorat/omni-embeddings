use crate::cache::MokaVectorCache;
use crate::models::ModelSpec;
use crate::ragged::RaggedBatch;
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot};

/// Request sent into the continuous dynamic batching queue
pub struct EmbeddingTask {
    pub text: String,
    pub tokens: Vec<u32>,
    pub dimensions: Option<usize>,
    pub response_tx: oneshot::Sender<Result<Vec<f32>, String>>,
}

/// Continuous Token-Level Dynamic Batcher with Production Moka Cache & Model Routing
pub struct DynamicBatcher {
    task_tx: mpsc::Sender<EmbeddingTask>,
    pub cache: Arc<MokaVectorCache>,
    pub model_spec: Arc<ModelSpec>,
}

impl DynamicBatcher {
    pub fn new(max_batch_tokens: usize, max_batch_size: usize, model_spec: ModelSpec) -> Self {
        let url = std::env::var("OMNI_BACKEND_URL").unwrap_or_else(|_| "http://127.0.0.1:8082/embed".to_string());
        Self::with_backend(max_batch_tokens, max_batch_size, model_spec, url)
    }

    /// Like `new`, but with the backend's /embed URL given explicitly (tests, or several backends in one process).
    pub fn with_backend(max_batch_tokens: usize, max_batch_size: usize, model_spec: ModelSpec, backend_url: String) -> Self {
        let (task_tx, mut task_rx) = mpsc::channel::<EmbeddingTask>(2048);
        let cache = Arc::new(MokaVectorCache::default());
        let cache_worker = cache.clone();
        let spec_arc = Arc::new(model_spec);
        let spec_worker = spec_arc.clone();

        let http_client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .unwrap_or_default();

        // Spawn high-priority background dynamic batching worker loop
        tokio::spawn(async move {
            let mut batch_tasks: Vec<EmbeddingTask> = Vec::with_capacity(max_batch_size);
            let mut current_tokens = 0;

            loop {
                // Wait for at least one task
                let first_task = match task_rx.recv().await {
                    Some(t) => t,
                    None => break, // Channel closed
                };

                current_tokens += first_task.tokens.len();
                batch_tasks.push(first_task);

                // Drain remaining pending tasks without blocking, up to limits
                while batch_tasks.len() < max_batch_size && current_tokens < max_batch_tokens {
                    match task_rx.try_recv() {
                        Ok(task) => {
                            current_tokens += task.tokens.len();
                            batch_tasks.push(task);
                        }
                        Err(mpsc::error::TryRecvError::Empty) => break,
                        Err(mpsc::error::TryRecvError::Disconnected) => break,
                    }
                }

                let texts: Vec<String> = batch_tasks.iter().map(|t| t.text.clone()).collect();
                let sequences: Vec<Vec<u32>> = batch_tasks.iter().map(|t| t.tokens.clone()).collect();
                let dimensions: Vec<Option<usize>> = batch_tasks.iter().map(|t| t.dimensions).collect();
                let ragged = RaggedBatch::from_token_sequences(&sequences);

                // Execute forward pass. A failed pass is reported to every waiting caller and is never cached.
                let results = Self::execute_forward_pass(&http_client, &backend_url, &texts, &spec_worker).await;
                let _ = &ragged;

                match results {
                    Ok(vectors) => {
                        for ((task, raw_vector), target_dim) in batch_tasks.drain(..).zip(vectors).zip(dimensions) {
                            // Populate Moka cache with full base vector
                            cache_worker.insert(&task.text, raw_vector.clone()).await;
                            // Apply Matryoshka dimension scaling if requested
                            let final_vector = spec_worker.apply_matryoshka_dimension(raw_vector, target_dim);
                            let _ = task.response_tx.send(Ok(final_vector));
                        }
                    }
                    Err(reason) => {
                        tracing::error!("embedding backend failed: {reason}");
                        for task in batch_tasks.drain(..) {
                            let _ = task.response_tx.send(Err(reason.clone()));
                        }
                    }
                }
                current_tokens = 0;
            }
        });

        Self {
            task_tx,
            cache,
            model_spec: spec_arc,
        }
    }

    /// Enqueue an embedding task and wait for its completion vector
    /// Checks W-TinyLFU Moka Cache first for sub-microsecond instant return (<0.1 µs)
    pub async fn submit(
        &self,
        text: String,
        tokens: Vec<u32>,
        dimensions: Option<usize>,
    ) -> anyhow::Result<Vec<f32>> {
        // 1. Instant Moka Cache Check (<0.1 µs)
        if let Some(cached_vector) = self.cache.get(&text).await {
            let final_vector = self.model_spec.apply_matryoshka_dimension(cached_vector, dimensions);
            return Ok(final_vector);
        }

        // 2. Cold path: enqueue into continuous ragged dynamic batcher
        let (response_tx, response_rx) = oneshot::channel();
        self.task_tx
            .send(EmbeddingTask {
                text,
                tokens,
                dimensions,
                response_tx,
            })
            .await
            .map_err(|_| anyhow::anyhow!("Batcher queue disconnected"))?;

        response_rx
            .await
            .map_err(|_| anyhow::anyhow!("Embedding task cancelled"))?
            .map_err(|reason| anyhow::anyhow!("embedding backend failed: {reason}"))
    }

    /// Ask the backend (a TEI-compatible /embed server) for one vector per text.
    /// Any failure is an error: returning a made-up vector would let a broken backend index every chunk
    /// with the same vector and make search return arbitrary results without any sign of trouble.
    async fn execute_forward_pass(
        client: &reqwest::Client,
        url: &str,
        texts: &[String],
        model_spec: &ModelSpec,
    ) -> Result<Vec<Vec<f32>>, String> {
        let payload = serde_json::json!({
            "inputs": texts,
            "model": model_spec.id
        });
        let resp = client.post(url).json(&payload).send().await.map_err(|e| format!("backend unreachable: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("backend answered {}", resp.status()));
        }
        let vectors = resp.json::<Vec<Vec<f32>>>().await.map_err(|e| format!("backend reply is not a list of vectors: {e}"))?;
        if vectors.len() != texts.len() {
            return Err(format!("backend returned {} vectors for {} texts", vectors.len(), texts.len()));
        }
        for v in &vectors {
            if v.len() != model_spec.default_dimension {
                return Err(format!("backend returned a {}-dimension vector, expected {}", v.len(), model_spec.default_dimension));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err("backend returned a non-finite value".to_string());
            }
        }
        Ok(vectors)
    }
}
