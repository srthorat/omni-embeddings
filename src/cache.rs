use moka::future::Cache;
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::model::InputKind;

/// One cached result: the raw pooled vector and the token count.
#[derive(Clone)]
pub struct Entry {
    pub vector: Arc<Vec<f32>>,
    pub tokens: usize,
}

/// W-TinyLFU cache of results. The key covers everything that changes the answer: the model, what the text is for
/// (query or passage), whether it may be truncated, and the text itself.
#[derive(Clone)]
pub struct VectorCache {
    cache: Cache<String, Entry>,
    model_id: Arc<str>,
    hits: Arc<AtomicU64>,
    misses: Arc<AtomicU64>,
}

impl VectorCache {
    pub fn new(model_id: &str, capacity: u64, ttl_secs: u64) -> Self {
        let cache = Cache::builder().max_capacity(capacity).time_to_idle(Duration::from_secs(ttl_secs)).build();
        Self { cache, model_id: model_id.into(), hits: Arc::new(AtomicU64::new(0)), misses: Arc::new(AtomicU64::new(0)) }
    }

    pub fn key(&self, kind: InputKind, truncate: bool, text: &str) -> String {
        let mut h = Sha256::new();
        h.update(self.model_id.as_bytes());
        h.update([0, kind as u8, truncate as u8, 0]);
        h.update(text.as_bytes());
        format!("{:x}", h.finalize())
    }

    pub async fn get(&self, key: &str) -> Option<Entry> {
        let found = self.cache.get(key).await;
        let counter = if found.is_some() { &self.hits } else { &self.misses };
        counter.fetch_add(1, Ordering::Relaxed);
        found
    }

    pub async fn insert(&self, key: String, entry: Entry) {
        self.cache.insert(key, entry).await;
    }

    /// (hits, misses, entries)
    pub fn stats(&self) -> (u64, u64, u64) {
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed), self.cache.entry_count())
    }

    /// Apply pending evictions so `stats` is exact (tests and /health).
    pub async fn sync(&self) {
        self.cache.run_pending_tasks().await;
    }
}
