use crate::error::EmbedError;
use crate::model::ModelSpec;
use async_trait::async_trait;

/// One text's result: the raw vector and how many tokens it used.
pub struct Embedded {
    pub vector: Vec<f32>,
    pub tokens: usize,
    /// The text was longer than the model's context and was cut to fit.
    pub truncated: bool,
}

/// Something that turns texts into vectors.
#[async_trait]
pub trait Backend: Send + Sync {
    fn spec(&self) -> &ModelSpec;
    /// Embed a batch: one result per text, in order. A text that cannot be embedded on its own account (longer than the
    /// model's context with `truncate=false`) gets its own error and the others are still computed. The outer error means
    /// the whole batch failed.
    async fn embed(&self, texts: Vec<String>, truncate: bool) -> Result<Vec<Result<Embedded, EmbedError>>, EmbedError>;
    /// How many texts the backend can work on at the same time in separate lanes. Lane 0 is the main one; lane 1, when there
    /// is one, is kept for short texts so a question does not wait for a long document to finish.
    fn lanes(&self) -> usize {
        1
    }
    /// `embed`, in a given lane. A backend with one lane ignores the number.
    async fn embed_in_lane(&self, _lane: usize, texts: Vec<String>, truncate: bool) -> Result<Vec<Result<Embedded, EmbedError>>, EmbedError> {
        self.embed(texts, truncate).await
    }
    /// Is the backend able to serve right now? Used by /health.
    async fn ready(&self) -> Result<(), EmbedError>;
    /// Short description for /health and logs.
    fn describe(&self) -> String;
}
