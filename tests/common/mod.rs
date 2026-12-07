#![allow(dead_code)]
use async_trait::async_trait;
use omni_embeddings::backend::{Backend, Embedded};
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
}

impl Mock {
    pub fn new() -> Arc<Self> {
        Self::slow(Duration::from_millis(0))
    }
    pub fn with_fast_lane(delay: Duration) -> Arc<Self> {
        Self::with_fast_lanes(delay, 1)
    }
    pub fn with_fast_lanes(delay: Duration, fast: usize) -> Arc<Self> {
        Arc::new(Self { spec: spec(), calls: Mutex::new(vec![]), call_count: AtomicUsize::new(0), fail: AtomicBool::new(false), panic: AtomicBool::new(false), delay, lanes: 1 + fast, lane_log: Mutex::new(vec![]) })
    }
    pub fn slow(delay: Duration) -> Arc<Self> {
        Arc::new(Self { spec: spec(), calls: Mutex::new(vec![]), call_count: AtomicUsize::new(0), fail: AtomicBool::new(false), panic: AtomicBool::new(false), delay, lanes: 1, lane_log: Mutex::new(vec![]) })
    }
}

pub fn vector_for(text: &str) -> Vec<f32> {
    let h = text.trim().bytes().fold(7u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32));
    (0..8).map(|i| ((h >> i) & 7) as f32 + 1.0 + i as f32).collect()
}

#[async_trait]
impl Backend for Mock {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    async fn embed(&self, texts: Vec<String>, truncate: bool) -> Result<Vec<Result<Embedded, EmbedError>>, EmbedError> {
        self.call_count.fetch_add(1, Ordering::SeqCst);
        self.calls.lock().unwrap().push((truncate, texts.clone()));
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        if self.panic.load(Ordering::SeqCst) {
            panic!("mock backend panicked");
        }
        if self.fail.load(Ordering::SeqCst) {
            return Err(EmbedError::Backend("mock failure".into()));
        }
        Ok(texts
            .iter()
            .map(|t| {
                let words = t.split_whitespace().count();
                if !truncate && words > 16 {
                    Err(EmbedError::TooLong(format!("{words} words is too long")))
                } else {
                    Ok(Embedded { vector: vector_for(t), tokens: words.min(16), truncated: words > 16 })
                }
            })
            .collect())
    }
    fn lanes(&self) -> usize {
        self.lanes
    }
    async fn embed_in_lane(&self, lane: usize, texts: Vec<String>, truncate: bool) -> Result<Vec<Result<Embedded, EmbedError>>, EmbedError> {
        self.lane_log.lock().unwrap().push(lane);
        self.embed(texts, truncate).await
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
