use crate::error::EmbedError;
use crate::model::ModelSpec;
use async_trait::async_trait;

/// One text, tokenized and ready for the model.
#[derive(Debug, Clone)]
pub struct Tokens {
    pub ids: Vec<u32>,
    /// The text was longer than the model's context and was cut to fit.
    pub truncated: bool,
}

/// One text's result: the raw vector and how many tokens it used.
pub struct Embedded {
    pub vector: Vec<f32>,
    pub tokens: usize,
    /// The text was longer than the model's context and was cut to fit.
    pub truncated: bool,
}

/// Something that turns texts into vectors, in two steps: tokenize (cheap, done before a text is queued, so a text that
/// is too long is refused at once and the queue is ordered by real length), then run the model (expensive, one lane at a time).
#[async_trait]
pub trait Backend: Send + Sync {
    fn spec(&self) -> &ModelSpec;
    /// Tokenize one text. With `truncate=false` a text longer than the model's context is `TooLong`.
    /// CPU work with no waiting: callers run it off the async threads for long texts.
    fn tokenize(&self, text: &str, truncate: bool) -> Result<Tokens, EmbedError>;
    /// Run the model on a batch: one result per input, in order. An error means the whole batch failed.
    async fn embed(&self, inputs: Vec<Tokens>) -> Result<Vec<Embedded>, EmbedError>;
    /// How many batches the backend can work on at the same time in separate lanes. Lane 0 is the main one; the others,
    /// when there are any, are kept for short texts so a question does not wait for a long document to finish.
    fn lanes(&self) -> usize {
        1
    }
    /// `embed`, in a given lane. A backend with one lane ignores the number.
    async fn embed_in_lane(&self, _lane: usize, inputs: Vec<Tokens>) -> Result<Vec<Embedded>, EmbedError> {
        self.embed(inputs).await
    }
    /// Is the backend able to serve right now? Used by /health.
    async fn ready(&self) -> Result<(), EmbedError>;
    /// Short description for /health and logs.
    fn describe(&self) -> String;
}
