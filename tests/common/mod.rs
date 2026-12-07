#![allow(dead_code)]
use async_trait::async_trait;
use omni_embeddings::backend::{Backend, Embedded};
use omni_embeddings::model::{InputKind, ModelSpec, Pooling};
use omni_embeddings::EmbedError;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub fn spec() -> ModelSpec {
    ModelSpec { id: "test/model".into(), dimension: 8, max_tokens: 16, pooling: Pooling::Mean, query_prefix: "q: ".into(), passage_prefix: "p: ".into(), matryoshka_dims: vec![4] }
}

/// A backend that makes up a vector from the text, and can be told to fail, be slow, or reject long inputs.
pub struct Mock {
    pub spec: ModelSpec,
    /// Texts the backend was asked for, one entry per backend call.
    pub calls: Mutex<Vec<(InputKind, bool, Vec<String>)>>,
    pub call_count: AtomicUsize,
    pub fail: AtomicBool,
    pub delay: Duration,
}

impl Mock {
    pub fn new() -> Arc<Self> {
        Arc::new(Self { spec: spec(), calls: Mutex::new(vec![]), call_count: AtomicUsize::new(0), fail: AtomicBool::new(false), delay: Duration::from_millis(0) })
    }
    pub fn slow(delay: Duration) -> Arc<Self> {
        Arc::new(Self { spec: spec(), calls: Mutex::new(vec![]), call_count: AtomicUsize::new(0), fail: AtomicBool::new(false), delay })
    }
}

pub fn vector_for(text: &str) -> Vec<f32> {
    let h = text.bytes().fold(7u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32));
    (0..8).map(|i| ((h >> i) & 7) as f32 + 1.0 + i as f32).collect()
}

#[async_trait]
impl Backend for Mock {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    async fn embed(&self, texts: Vec<String>, kind: InputKind, truncate: bool) -> Result<Vec<Embedded>, EmbedError> {
        self.call_count.fetch_add(1, Ordering::SeqCst);
        self.calls.lock().unwrap().push((kind, truncate, texts.clone()));
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        if self.fail.load(Ordering::SeqCst) {
            return Err(EmbedError::Backend("mock failure".into()));
        }
        if !truncate {
            if let Some(t) = texts.iter().find(|t| t.split_whitespace().count() > 16) {
                return Err(EmbedError::TooLong(format!("{} words is too long", t.split_whitespace().count())));
            }
        }
        Ok(texts.iter().map(|t| Embedded { vector: vector_for(&self.spec.prefixed(t, kind)), tokens: t.split_whitespace().count() }).collect())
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
