use crate::backend::{Backend, Embedded};
use crate::error::EmbedError;
use crate::model::{InputKind, ModelSpec};
use async_trait::async_trait;
use std::time::Duration;

/// A TEI-compatible server (`POST /embed`) doing the work. It is asked for raw, unnormalised vectors; this server normalises.
pub struct RemoteBackend {
    spec: ModelSpec,
    url: String,
    client: reqwest::Client,
    retries: usize,
}

impl RemoteBackend {
    pub fn new(spec: ModelSpec, url: String, timeout: Duration, retries: usize) -> Self {
        let client = reqwest::Client::builder().timeout(timeout).build().unwrap_or_default();
        Self { spec, url, client, retries }
    }

    async fn call(&self, texts: &[String], truncate: bool) -> Result<Vec<Vec<f32>>, String> {
        let payload = serde_json::json!({"inputs": texts, "normalize": false, "truncate": truncate});
        let resp = self.client.post(&self.url).json(&payload).send().await.map_err(|e| format!("backend unreachable: {e}"))?;
        let status = resp.status();
        if !status.is_success() {
            return Err(format!("backend answered {status}"));
        }
        let vectors = resp.json::<Vec<Vec<f32>>>().await.map_err(|e| format!("backend reply is not a list of vectors: {e}"))?;
        if vectors.len() != texts.len() {
            return Err(format!("backend returned {} vectors for {} texts", vectors.len(), texts.len()));
        }
        for v in &vectors {
            if v.len() != self.spec.dimension {
                return Err(format!("backend returned a {}-dimension vector, expected {}", v.len(), self.spec.dimension));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err("backend returned a non-finite value".to_string());
            }
        }
        Ok(vectors)
    }
}

#[async_trait]
impl Backend for RemoteBackend {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    async fn embed(&self, texts: Vec<String>, kind: InputKind, truncate: bool) -> Result<Vec<Embedded>, EmbedError> {
        let prefixed: Vec<String> = texts.iter().map(|t| self.spec.prefixed(t, kind)).collect();
        let mut last = String::new();
        for attempt in 0..=self.retries {
            match self.call(&prefixed, truncate).await {
                Ok(vectors) => {
                    // The remote server does not report token counts; about four characters a token is only an estimate.
                    return Ok(vectors.into_iter().zip(&prefixed).map(|(vector, t)| Embedded { vector, tokens: t.chars().count().div_ceil(4) }).collect());
                }
                Err(e) => {
                    last = e;
                    if attempt < self.retries {
                        tokio::time::sleep(Duration::from_millis(100 * (attempt as u64 + 1))).await;
                    }
                }
            }
        }
        Err(EmbedError::Backend(last))
    }

    async fn ready(&self) -> Result<(), EmbedError> {
        self.call(&["ping".to_string()], true).await.map(|_| ()).map_err(EmbedError::Unavailable)
    }

    fn describe(&self) -> String {
        format!("remote TEI-compatible backend at {}", self.url)
    }
}
