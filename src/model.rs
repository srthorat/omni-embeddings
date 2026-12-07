use crate::error::EmbedError;
use serde::Serialize;

/// The one model this server runs.
pub const MODEL_ID: &str = "BAAI/bge-m3";
pub const DIMENSION: usize = 1024;

/// What the server knows about the model it serves.
#[derive(Debug, Clone, Serialize)]
pub struct ModelSpec {
    pub id: String,
    pub dimension: usize,
    /// Longest input, in tokens, the model accepts.
    pub max_tokens: usize,
}

impl ModelSpec {
    /// Check a requested output size. bge-m3 was not trained to be cut down, so only the full size is allowed.
    pub fn check_dimensions(&self, requested: Option<usize>) -> Result<usize, EmbedError> {
        match requested {
            None => Ok(self.dimension),
            Some(d) if d == self.dimension => Ok(d),
            Some(d) => Err(EmbedError::BadRequest(format!("{} only supports {} dimensions, not {d}", self.id, self.dimension))),
        }
    }
}

/// Scale to unit length when asked. A zero vector is left alone rather than turned into NaN.
pub fn shape(mut v: Vec<f32>, normalize: bool) -> Vec<f32> {
    if normalize {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        }
    }
    v
}

/// Remove leading and trailing whitespace, as sentencepiece does for this model. Left in, the Rust tokenizer adds a stray "▁" token
/// that the reference implementation does not, and the vector drifts.
pub fn clean(text: &str) -> &str {
    text.trim()
}
