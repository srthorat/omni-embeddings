#![allow(dead_code)]
use async_trait::async_trait;
use omni_embeddings::backend::{Backend, Embedded, Tokens};
use std::collections::HashMap;
use omni_embeddings::model::ModelSpec;
use omni_embeddings::EmbedError;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub fn spec() -> ModelSpec {
    ModelSpec { id: "test/model".into(), dimension: 8, max_tokens: 16 }
}

/// A backend that makes up a vector from the text, and can be told to fail, panic, be slow, or reject long inputs.
pub struct Mock {
    pub spec: ModelSpec,
    /// Texts the backend was asked for, one entry per backend call.
    pub calls: Mutex<Vec<(bool, Vec<String>)>>,
    pub call_count: AtomicUsize,
    pub fail: AtomicBool,
    pub panic: AtomicBool,
    pub delay: Duration,
    /// 2 gives the mock a fast lane.
    pub lanes: usize,
    /// The lane each backend call ran in.
    pub lane_log: Mutex<Vec<usize>>,
    /// Every text tokenized so far, by its tokens.
    pub texts: Mutex<HashMap<Vec<u32>, String>>,
    /// How many times the tokenizer was called.
    pub tokenize_count: AtomicUsize,
}

impl Mock {
    pub fn new() -> Arc<Self> {
        Self::slow(Duration::from_millis(0))
    }
    pub fn with_fast_lane(delay: Duration) -> Arc<Self> {
        Self::with_fast_lanes(delay, 1)
    }
    pub fn with_fast_lanes(delay: Duration, fast: usize) -> Arc<Self> {
        Arc::new(Self { spec: spec(), calls: Mutex::new(vec![]), call_count: AtomicUsize::new(0), fail: AtomicBool::new(false), panic: AtomicBool::new(false), delay, lanes: 1 + fast, lane_log: Mutex::new(vec![]), texts: Mutex::new(HashMap::new()), tokenize_count: AtomicUsize::new(0) })
    }
    pub fn slow(delay: Duration) -> Arc<Self> {
        Arc::new(Self { spec: spec(), calls: Mutex::new(vec![]), call_count: AtomicUsize::new(0), fail: AtomicBool::new(false), panic: AtomicBool::new(false), delay, lanes: 1, lane_log: Mutex::new(vec![]), texts: Mutex::new(HashMap::new()), tokenize_count: AtomicUsize::new(0) })
    }
}

pub fn vector_for(text: &str) -> Vec<f32> {
    let h = text.trim().bytes().fold(7u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32));
    (0..8).map(|i| ((h >> i) & 7) as f32 + 1.0 + i as f32).collect()
}

/// The mock's tokenizer: one token per word, at most `max_tokens` of them.
fn word_ids(text: &str) -> Vec<u32> {
    text.split_whitespace().map(|w| w.bytes().fold(7u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32))).collect()
}

#[async_trait]
impl Backend for Mock {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn tokenize(&self, text: &str, truncate: bool) -> Result<Tokens, EmbedError> {
        self.tokenize_count.fetch_add(1, Ordering::SeqCst);
        if text.contains("TOKENIZER-BUG") {
            panic!("mock tokenizer panicked");
        }
        let mut ids = word_ids(text);
        let words = ids.len();
        if words > self.spec.max_tokens {
            if !truncate {
                return Err(EmbedError::TooLong(format!("{words} words is too long")));
            }
            ids.truncate(self.spec.max_tokens);
        }
        // remember the text, so `embed` can make its vector and the tests can see which texts were sent
        self.texts.lock().unwrap().insert(ids.clone(), text.to_string());
        Ok(Tokens { ids, truncated: words > self.spec.max_tokens })
    }
    async fn embed(&self, inputs: Vec<Tokens>) -> Result<Vec<Embedded>, EmbedError> {
        self.call_count.fetch_add(1, Ordering::SeqCst);
        let texts: Vec<String> = inputs.iter().map(|t| self.texts.lock().unwrap().get(&t.ids).cloned().unwrap_or_default()).collect();
        self.calls.lock().unwrap().push((inputs.iter().any(|t| t.truncated), texts.clone()));
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        if self.panic.load(Ordering::SeqCst) {
            panic!("mock backend panicked");
        }
        if self.fail.load(Ordering::SeqCst) {
            return Err(EmbedError::Backend("mock failure".into()));
        }
        Ok(inputs.iter().zip(&texts).map(|(t, text)| Embedded { vector: vector_for(text), tokens: t.ids.len(), truncated: t.truncated }).collect())
    }
    fn lanes(&self) -> usize {
        self.lanes
    }
    async fn embed_in_lane(&self, lane: usize, inputs: Vec<Tokens>) -> Result<Vec<Embedded>, EmbedError> {
        self.lane_log.lock().unwrap().push(lane);
        self.embed(inputs).await
    }
    async fn ready(&self) -> Result<(), EmbedError> {
        if self.fail.load(Ordering::SeqCst) {
            Err(EmbedError::Unavailable("mock is down".into()))
        } else {
            Ok(())
        }
    }
    fn describe(&self) -> String {
        "mock".into()
    }
}
