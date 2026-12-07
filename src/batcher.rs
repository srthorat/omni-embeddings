use crate::backend::Backend;
use crate::cache::{Entry, VectorCache};
use crate::error::EmbedError;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};

type Waiter = oneshot::Sender<Result<Entry, EmbedError>>;
type Inflight = Arc<Mutex<HashMap<String, Vec<Waiter>>>>;

struct Task {
    key: String,
    text: String,
    truncate: bool,
}

/// Collects texts that arrive close together into one backend call, answers repeats from the cache,
/// and makes concurrent requests for the same new text share one computation.
pub struct Batcher {
    pub backend: Arc<dyn Backend>,
    pub cache: VectorCache,
    tx: mpsc::Sender<Task>,
    inflight: Inflight,
    /// False once the collector task has ended for any reason (it should only end at shutdown).
    alive: Arc<AtomicBool>,
}

#[derive(Clone, Copy)]
pub struct BatchConfig {
    pub max_batch_size: usize,
    /// How long to wait for more texts after the first one arrives.
    pub max_wait: Duration,
    /// Texts allowed to wait for a batch. More than this is refused with "overloaded" instead of queueing without limit.
    pub queue_depth: usize,
    pub cache_capacity: u64,
    pub cache_ttl_secs: u64,
}

/// The map only holds lists of waiters, so it stays valid even if a thread panicked while holding the lock.
fn lock(m: &Inflight) -> MutexGuard<'_, HashMap<String, Vec<Waiter>>> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Tell everyone waiting for `key` how it ended.
fn finish(inflight: &Inflight, key: &str, outcome: &Result<Entry, EmbedError>) {
    let waiters = lock(inflight).remove(key).unwrap_or_default();
    for w in waiters {
        let _ = w.send(outcome.clone());
    }
}

/// Marks the batcher dead when the collector task ends, including by panic.
struct AliveGuard(Arc<AtomicBool>);
impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

impl Batcher {
    pub fn new(backend: Arc<dyn Backend>, cfg: BatchConfig) -> Self {
        let (tx, mut rx) = mpsc::channel::<Task>(cfg.queue_depth.max(1));
        let cache = VectorCache::new(&backend.spec().id, cfg.cache_capacity, cfg.cache_ttl_secs);
        let inflight: Inflight = Arc::default();
        let alive = Arc::new(AtomicBool::new(true));

        let (b, c, f, a) = (backend.clone(), cache.clone(), inflight.clone(), alive.clone());
        tokio::spawn(async move {
            let _guard = AliveGuard(a);
            while let Some(first) = rx.recv().await {
                let mut tasks = vec![first];
                let deadline = tokio::time::Instant::now() + cfg.max_wait;
                while tasks.len() < cfg.max_batch_size {
                    match tokio::time::timeout_at(deadline, rx.recv()).await {
                        Ok(Some(t)) => tasks.push(t),
                        _ => break,
                    }
                }
                // one backend call per `truncate` value: it changes what the backend does with the text
                let mut groups: HashMap<bool, Vec<Task>> = HashMap::new();
                for t in tasks {
                    groups.entry(t.truncate).or_default().push(t);
                }
                for (truncate, group) in groups {
                    let (b, c, f) = (b.clone(), c.clone(), f.clone());
                    tokio::spawn(async move {
                        let texts: Vec<String> = group.iter().map(|t| t.text.clone()).collect();
                        // The backend call runs in its own task, so a panic in it comes back here as an error and
                        // every waiter below is still answered: nobody is left waiting for a result that will never come.
                        let result = match tokio::spawn({
                            let b = b.clone();
                            async move { b.embed(texts, truncate).await }
                        })
                        .await
                        {
                            Ok(Ok(v)) if v.len() == group.len() => Ok(v),
                            Ok(Ok(v)) => Err(EmbedError::Backend(format!("backend returned {} results for {} texts", v.len(), group.len()))),
                            Ok(Err(e)) => Err(e),
                            Err(join) => Err(EmbedError::Backend(format!("embedding task failed: {join}"))),
                        };
                        match result {
                            Ok(vectors) => {
                                for (task, e) in group.into_iter().zip(vectors) {
                                    let entry = Entry { vector: Arc::new(e.vector), tokens: e.tokens };
                                    c.insert(task.key.clone(), entry.clone()).await;
                                    finish(&f, &task.key, &Ok(entry));
                                }
                            }
                            Err(e) => {
                                tracing::error!("embedding failed: {e}");
                                for task in group {
                                    finish(&f, &task.key, &Err(e.clone()));
                                }
                            }
                        }
                    });
                }
            }
        });
        Self { backend, cache, tx, inflight, alive }
    }

    /// False if the batching task has stopped; the server cannot serve then.
    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst)
    }

    /// Embed one text. Cache hit: no computation. Same text already being computed: share that result.
    pub async fn submit(&self, text: String, truncate: bool) -> Result<Entry, EmbedError> {
        if !self.is_alive() {
            return Err(EmbedError::Unavailable("the batching task has stopped".into()));
        }
        let key = self.cache.key(truncate, &text);
        if let Some(hit) = self.cache.get(&key).await {
            return Ok(hit);
        }
        let (tx, rx) = oneshot::channel();
        let first = {
            let mut map = lock(&self.inflight);
            let slot = map.entry(key.clone()).or_default();
            slot.push(tx);
            slot.len() == 1
        };
        if first {
            if let Err(e) = self.tx.try_send(Task { key: key.clone(), text, truncate }) {
                let err = match e {
                    mpsc::error::TrySendError::Full(_) => EmbedError::Overloaded("too many texts are waiting; retry shortly".into()),
                    mpsc::error::TrySendError::Closed(_) => EmbedError::Unavailable("the batching queue is closed".into()),
                };
                // others may already be waiting on this key: they get the same answer
                finish(&self.inflight, &key, &Err(err));
            }
        }
        rx.await.map_err(|_| EmbedError::Unavailable("the embedding task was dropped".into()))?
    }
}
