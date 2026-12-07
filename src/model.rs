use crate::error::EmbedError;
use serde::Serialize;

/// What a text is for. Some models (e5) are trained with different prefixes for the two.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum InputKind {
    Query,
    Passage,
}

impl InputKind {
    pub fn parse(s: Option<&str>) -> Result<Self, EmbedError> {
        match s.map(|s| s.to_ascii_lowercase()).as_deref() {
            None | Some("passage") | Some("document") => Ok(InputKind::Passage),
            Some("query") => Ok(InputKind::Query),
            Some(other) => Err(EmbedError::BadRequest(format!("input_type must be \"query\" or \"passage\", got {other:?}"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Pooling {
    Mean,
    Cls,
}

/// The facts the server needs about the model it serves. Every field comes from the model's own files or an explicit flag;
/// an unknown model is refused instead of being served with guessed settings.
#[derive(Debug, Clone, Serialize)]
pub struct ModelSpec {
    pub id: String,
    pub dimension: usize,
    /// Longest input, in tokens, the model accepts.
    pub max_tokens: usize,
    pub pooling: Pooling,
    pub query_prefix: String,
    pub passage_prefix: String,
    /// Smaller sizes the model was trained to be cut down to (Matryoshka). Empty: the full dimension only.
    pub matryoshka_dims: Vec<usize>,
}

/// Settings a model family needs that its files do not say.
pub struct Family {
    pub pooling: Pooling,
    pub query_prefix: &'static str,
    pub passage_prefix: &'static str,
}

/// Families whose settings are known and tested. Matching is by model id.
pub fn known_family(id: &str) -> Option<Family> {
    let id = id.to_ascii_lowercase();
    if id.contains("multilingual-e5") || id.contains("/e5-") {
        return Some(Family { pooling: Pooling::Mean, query_prefix: "query: ", passage_prefix: "passage: " });
    }
    if id.contains("bge-m3") {
        return Some(Family { pooling: Pooling::Cls, query_prefix: "", passage_prefix: "" });
    }
    None
}

impl ModelSpec {
    /// Prefix text with what the model expects for this kind of input.
    pub fn prefixed(&self, text: &str, kind: InputKind) -> String {
        let p = match kind {
            InputKind::Query => &self.query_prefix,
            InputKind::Passage => &self.passage_prefix,
        };
        // Leading and trailing whitespace is dropped, as sentencepiece does for these models; left in, the Rust tokenizer
        // adds a stray "▁" token that the reference implementation does not, and the vector drifts (cosine 0.978 on "hello world ").
        format!("{p}{}", text.trim())
    }

    /// Check a requested output size. Only the full size or a size the model was trained for is allowed.
    pub fn check_dimensions(&self, requested: Option<usize>) -> Result<usize, EmbedError> {
        match requested {
            None => Ok(self.dimension),
            Some(d) if d == self.dimension || self.matryoshka_dims.contains(&d) => Ok(d),
            Some(d) => {
                let mut ok = vec![self.dimension];
                ok.extend(&self.matryoshka_dims);
                Err(EmbedError::BadRequest(format!("{} does not support {d} dimensions; use one of {ok:?}", self.id)))
            }
        }
    }
}

/// Shorten to `dim` (if smaller) and, if asked, scale to unit length.
pub fn shape(mut v: Vec<f32>, dim: usize, normalize: bool) -> Vec<f32> {
    v.truncate(dim);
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
