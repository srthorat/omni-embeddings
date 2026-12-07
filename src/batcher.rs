use crate::backend::Backend;
use crate::cache::{Entry, VectorCache};
use crate::error::EmbedError;
use crate::model::InputKind;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};

type Waiter = oneshot::Sender<Result<Entry, EmbedError>>;

struct Task {
    key: String,
    text: String,
    kind: InputKind,
    truncate: bool,
}

/// Collects texts that arrive close together into one backend call, answers repeats from the cache,
/// and makes concurrent requests for the same new text share one computation.
pub struct Batcher {
    pub backend: Arc<dyn Backend>,
    pub cache: VectorCache,
    tx: mpsc::Sender<Task>,
    inflight: Arc<Mutex<HashMap<String, Vec<Waiter>>>>,
}

#[derive(Clone, Copy)]
pub struct BatchConfig {
    pub max_batch_size: usize,
    /// How long to wait for more texts after the first one arrives.
    pub max_wait: Duration,
    pub cache_capacity: u64,
    pub cache_ttl_secs: u64,
}

impl Batcher {
    pub fn new(backend: Arc<dyn Backend>, cfg: BatchConfig) -> Self {
        let (tx, mut rx) = mpsc::channel::<Task>(4096);
        let cache = VectorCache::new(&backend.spec().id, cfg.cache_capacity, cfg.cache_ttl_secs);
        let inflight: Arc<Mutex<HashMap<String, Vec<Waiter>>>> = Arc::default();

        let (b, c, f) = (backend.clone(), cache.clone(), inflight.clone());
        tokio::spawn(async move {
            while let Some(first) = rx.recv().await {
                let mut tasks = vec![first];
                let deadline = tokio::time::Instant::now() + cfg.max_wait;
                while tasks.len() < cfg.max_batch_size {
                    match tokio::time::timeout_at(deadline, rx.recv()).await {
                        Ok(Some(t)) => tasks.push(t),
                        _ => break,
                    }
                }
                // one backend call per (kind, truncate): they change what the backend does with the text
                let mut groups: HashMap<(InputKind, bool), Vec<Task>> = HashMap::new();
                for t in tasks {
                    groups.entry((t.kind, t.truncate)).or_default().push(t);
                }
                for ((kind, truncate), group) in groups {
                    let (b, c, f) = (b.clone(), c.clone(), f.clone());
                    tokio::spawn(async move {
                        let texts: Vec<String> = group.iter().map(|t| t.text.clone()).collect();
                        let result = b.embed(texts, kind, truncate).await;
                        let result = match result {
                            Ok(v) if v.len() != group.len() => Err(EmbedError::Backend(format!("backend returned {} results for {} texts", v.len(), group.len()))),
                            other => other,
                        };
                        for (i, task) in group.into_iter().enumerate() {
                            let outcome = match &result {
                                Ok(v) => Ok(Entry { vector: Arc::new(v[i].vector.clone()), tokens: v[i].tokens }),
                                Err(e) => Err(e.clone()),
                            };
                            if let Ok(entry) = &outcome {
                                c.insert(task.key.clone(), entry.clone()).await;
                            } else if let Err(e) = &outcome {
                                tracing::error!("embedding failed: {e}");
                            }
                            let waiters = f.lock().expect("inflight lock").remove(&task.key).unwrap_or_default();
                            for w in waiters {
                                let _ = w.send(outcome.clone());
                            }
                        }
                    });
                }
            }
        });
        Self { backend, cache, tx, inflight }
    }

    /// Embed one text. Cache hit: no computation. Same text already being computed: share that result.
    pub async fn submit(&self, text: String, kind: InputKind, truncate: bool) -> Result<Entry, EmbedError> {
        let key = self.cache.key(kind, truncate, &text);
        if let Some(hit) = self.cache.get(&key).await {
            return Ok(hit);
        }
        let (tx, rx) = oneshot::channel();
        let first = {
            let mut map = self.inflight.lock().expect("inflight lock");
            let slot = map.entry(key.clone()).or_default();
            slot.push(tx);
            slot.len() == 1
        };
        if first && self.tx.send(Task { key: key.clone(), text, kind, truncate }).await.is_err() {
            self.inflight.lock().expect("inflight lock").remove(&key);
            return Err(EmbedError::Unavailable("batching queue is closed".into()));
        }
        rx.await.map_err(|_| EmbedError::Unavailable("embedding task was dropped".into()))?
    }
}
