use crate::backend::Backend;
use crate::cache::{Entry, VectorCache};
use crate::error::EmbedError;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot, Notify, Semaphore};

type Waiter = oneshot::Sender<Result<Entry, EmbedError>>;
type Inflight = Arc<Mutex<HashMap<String, Vec<Waiter>>>>;

struct Task {
    /// Names the computation: requests with the same key share one result.
    key: String,
    /// Where the result is cached. It does not depend on `truncate`: a text that fits gives the same vector either way.
    cache_key: String,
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
    /// Batch mode only: extra time to wait for more texts before starting a batch. 0 starts as soon as the model is free.
    pub max_wait: Duration,
    /// Batches the model may run at the same time.
    pub concurrency: usize,
    /// false (the default): texts run one at a time, shortest first. true: texts waiting together run as one padded batch,
    /// which can be faster with many cores but makes a text's vector depend slightly on its batch (int8).
    pub batch: bool,
    /// One-at-a-time mode: a text that has waited this long goes next whatever its length.
    pub max_starve: Duration,
    /// Cache: treat texts that differ only in case, spacing or end punctuation as the same text.
    pub cache_loose: bool,
    /// Texts of at most this many bytes count as short (questions): they may use a fast lane and are grouped with each other.
    pub fast_lane_bytes: usize,
    /// Most short texts run together as one batch in the main lane. 1: each alone.
    pub group_short: usize,
    /// Most long texts run together as one batch in the main lane. 1: each alone.
    pub group_long: usize,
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

/// Run one group of texts through the backend and answer everyone waiting on them.
async fn run_group(backend: &Arc<dyn Backend>, cache: &VectorCache, inflight: &Inflight, group: Vec<Task>, truncate: bool, lane: usize) {
    let texts: Vec<String> = group.iter().map(|t| t.text.clone()).collect();
    // The backend call runs in its own task, so a panic in it comes back here as an error and
    // every waiter below is still answered: nobody is left waiting for a result that will never come.
    let result = match tokio::spawn({
        let b = backend.clone();
        async move { b.embed_in_lane(lane, texts, truncate).await }
    })
    .await
    {
        Ok(Ok(v)) if v.len() == group.len() => Ok(v),
        Ok(Ok(v)) => Err(EmbedError::Backend(format!("backend returned {} results for {} texts", v.len(), group.len()))),
        Ok(Err(e)) => Err(e),
        Err(join) => Err(EmbedError::Backend(format!("embedding task failed: {join}"))),
    };
    match result {
        Ok(results) => {
            for (task, result) in group.into_iter().zip(results) {
                match result {
                    Ok(e) => {
                        let entry = Entry { vector: Arc::new(e.vector), tokens: e.tokens, truncated: e.truncated };
                        cache.insert(task.cache_key, entry.clone()).await;
                        finish(inflight, &task.key, &Ok(entry));
                    }
                    // this text's own problem (too long): only its callers hear about it, and it is not cached
                    Err(e) => finish(inflight, &task.key, &Err(e)),
                }
            }
        }
        Err(e) => {
            tracing::error!("embedding failed: {e}");
            for task in group {
                finish(inflight, &task.key, &Err(e.clone()));
            }
        }
    }
}

impl Batcher {
    pub fn new(backend: Arc<dyn Backend>, cfg: BatchConfig) -> Self {
        let (tx, mut rx) = mpsc::channel::<Task>(cfg.queue_depth.max(1));
        let cache = VectorCache::new(&backend.spec().id, cfg.cache_capacity, cfg.cache_ttl_secs).loose(cfg.cache_loose);
        let inflight: Inflight = Arc::default();
        let alive = Arc::new(AtomicBool::new(true));
        // one permit per batch the model may run at once
        let slots = Arc::new(Semaphore::new(cfg.concurrency.max(1)));

        let (b, c, f, a) = (backend.clone(), cache.clone(), inflight.clone(), alive.clone());
        tokio::spawn(async move {
            let _guard = AliveGuard(a);
            // texts taken from the queue and not yet started, with when each arrived
            let mut pending: Vec<(tokio::time::Instant, Task)> = Vec::new();
            // extra copies of the model, kept for short texts (one-at-a-time mode only): the lane numbers that are free
            let fast: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(if cfg.batch { vec![] } else { (1..b.lanes()).rev().collect() }));
            // told whenever a text finishes, so the loop looks again for work it can start
            let freed = Arc::new(Notify::new());
            let mut open = true;
            loop {
                if pending.is_empty() {
                    if !open {
                        break;
                    }
                    match rx.recv().await {
                        Some(t) => pending.push((tokio::time::Instant::now(), t)),
                        None => break,
                    }
                }
                if cfg.batch {
                    // Wait until the model is free; everything that arrived meanwhile goes together as one padded batch.
                    let permit = match slots.clone().acquire_owned().await {
                        Ok(p) => p,
                        Err(_) => break,
                    };
                    if !cfg.max_wait.is_zero() {
                        let deadline = tokio::time::Instant::now() + cfg.max_wait;
                        while pending.len() < cfg.max_batch_size {
                            match tokio::time::timeout_at(deadline, rx.recv()).await {
                                Ok(Some(t)) => pending.push((tokio::time::Instant::now(), t)),
                                _ => break,
                            }
                        }
                    }
                    while pending.len() < cfg.max_batch_size.max(1) {
                        match rx.try_recv() {
                            Ok(t) => pending.push((tokio::time::Instant::now(), t)),
                            Err(_) => break,
                        }
                    }
                    // one backend call per `truncate` value: it changes what the backend does with the text
                    let mut groups: HashMap<bool, Vec<Task>> = HashMap::new();
                    for (_, t) in pending.drain(..) {
                        groups.entry(t.truncate).or_default().push(t);
                    }
                    let (b, c, f) = (b.clone(), c.clone(), f.clone());
                    tokio::spawn(async move {
                        let _permit = permit;
                        for (truncate, group) in groups {
                            run_group(&b, &c, &f, group, truncate, 0).await;
                        }
                    });
                    continue;
                }

                // One text at a time, shortest first: a caller's question is not kept waiting behind a long document, and a
                // text's vector does not depend on what happened to be queued with it. The queue is bounded, so a server that
                // cannot keep up refuses new texts instead of piling them up.
                while pending.len() < cfg.max_batch_size.max(1) {
                    match rx.try_recv() {
                        Ok(t) => pending.push((tokio::time::Instant::now(), t)),
                        Err(_) => break,
                    }
                }
                let mut started = false;
                // the main lane first (it has every thread, so a lone text is fastest there): shortest first, except that a
                // text that has waited longer than `max_starve` goes next whatever its length, so long texts are not starved
                if let Ok(permit) = slots.clone().try_acquire_owned() {
                    let now = tokio::time::Instant::now();
                    let oldest = pending.iter().enumerate().min_by_key(|(_, (at, _))| *at).map(|(i, (at, _))| (i, now.duration_since(*at)));
                    let next = match oldest {
                        Some((i, waited)) if waited >= cfg.max_starve => i,
                        _ => pending.iter().enumerate().min_by_key(|(_, (_, t))| t.text.len()).map(|(i, _)| i).unwrap_or(0),
                    };
                    let (_, task) = pending.swap_remove(next);
                    // With several threads, texts of the same kind that are waiting together go as one batch, which uses the
                    // threads better: short texts (questions) with each other, long ones (documents) with each other, never
                    // mixed, so a question is not padded to a document's length or held up by one.
                    let short = task.text.len() <= cfg.fast_lane_bytes;
                    let limit = if short { cfg.group_short.max(1) } else { cfg.group_long.max(1) };
                    let truncate = task.truncate;
                    let mut group = vec![task];
                    while group.len() < limit {
                        let more = pending
                            .iter()
                            .enumerate()
                            .filter(|(_, (_, t))| (t.text.len() <= cfg.fast_lane_bytes) == short && t.truncate == truncate)
                            .min_by_key(|(_, (_, t))| t.text.len())
                            .map(|(i, _)| i);
                        match more {
                            Some(i) => group.push(pending.swap_remove(i).1),
                            None => break,
                        }
                    }
                    let (b, c, f, freed) = (b.clone(), c.clone(), f.clone(), freed.clone());
                    let waiting = pending.len();
                    tokio::spawn(async move {
                        let started = tokio::time::Instant::now();
                        let texts = group.len();
                        run_group(&b, &c, &f, group, truncate, 0).await;
                        tracing::debug!(texts, still_waiting = waiting, ms = started.elapsed().as_secs_f64() * 1000.0, "main lane ran a group");
                        drop(permit);
                        freed.notify_one();
                    });
                    started = true;
                }
                // the fast lanes: while the main lane is busy, short texts run beside it (and beside each other)
                loop {
                    let shortest = pending.iter().enumerate().min_by_key(|(_, (_, t))| t.text.len()).map(|(i, (_, t))| (i, t.text.len()));
                    let Some((i, len)) = shortest else { break };
                    if len > cfg.fast_lane_bytes {
                        break;
                    }
                    let Some(lane) = fast.lock().unwrap_or_else(|p| p.into_inner()).pop() else { break };
                    let (_, task) = pending.swap_remove(i);
                    let (b, c, f, freed, fast) = (b.clone(), c.clone(), f.clone(), freed.clone(), fast.clone());
                    tokio::spawn(async move {
                        let truncate = task.truncate;
                        run_group(&b, &c, &f, vec![task], truncate, lane).await;
                        fast.lock().unwrap_or_else(|p| p.into_inner()).push(lane);
                        freed.notify_one();
                    });
                    started = true;
                }
                if !started {
                    // every lane is busy: wait for one to finish or for another text to arrive
                    tokio::select! {
                        _ = freed.notified() => {}
                        t = rx.recv(), if open => match t {
                            Some(t) => pending.push((tokio::time::Instant::now(), t)),
                            None => open = false,
                        },
                    }
                }
            }
            // the queue is closed for good: nobody may be left waiting
            for (_, t) in pending.drain(..) {
                finish(&f, &t.key, &Err(EmbedError::Unavailable("the batching task is stopping".into())));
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
        let cache_key = self.cache.key(&text);
        if let Some(hit) = self.cache.get(&cache_key).await {
            if hit.truncated && !truncate {
                // the cached vector is of the cut text; this caller asked for the whole text or nothing
                return Err(EmbedError::TooLong(format!(
                    "the text is longer than the {} tokens {} accepts (send truncate=true to cut it)",
                    self.backend.spec().max_tokens,
                    self.backend.spec().id
                )));
            }
            return Ok(hit);
        }
        let key = format!("{}{cache_key}", u8::from(truncate));
        let (tx, rx) = oneshot::channel();
        let first = {
            let mut map = lock(&self.inflight);
            let slot = map.entry(key.clone()).or_default();
            slot.push(tx);
            slot.len() == 1
        };
        if first {
            if let Err(e) = self.tx.try_send(Task { key: key.clone(), cache_key, text, truncate }) {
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
