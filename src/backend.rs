use crate::error::EmbedError;
use crate::model::ModelSpec;
use async_trait::async_trait;

/// One text's result: the raw vector and how many tokens it used.
pub struct Embedded {
    pub vector: Vec<f32>,
    pub tokens: usize,
}

/// Something that turns texts into vectors.
#[async_trait]
pub trait Backend: Send + Sync {
    fn spec(&self) -> &ModelSpec;
    /// Embed a batch. `truncate=false` makes a text longer than the model's context an error.
    async fn embed(&self, texts: Vec<String>, truncate: bool) -> Result<Vec<Embedded>, EmbedError>;
    /// Is the backend able to serve right now? Used by /health.
    async fn ready(&self) -> Result<(), EmbedError>;
    /// Short description for /health and logs.
    fn describe(&self) -> String;
}
