use crate::backend::{Backend, Tokens};
use crate::cache::{Entry, VectorCache};
use crate::error::EmbedError;
use futures::FutureExt;
use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot, Notify, Semaphore};
use tokio::time::Instant;

type Waiter = oneshot::Sender<Result<Entry, EmbedError>>;
type Inflight = Arc<Mutex<HashMap<String, Vec<Waiter>>>>;

/// One text waiting for the model, already tokenized.
struct Task {
    /// Names the computation: requests with the same key share one result.
    key: String,
    /// Where the result is cached.
    cache_key: String,
    tokens: Tokens,
    /// When the text was accepted; `max_starve` counts from here.
    queued: Instant,
}

/// Runs its closure when dropped: a lane is handed back even if the task that held it ended by a panic, so one bad run
/// cannot leave a lane marked busy for ever.
struct OnDrop<F: FnOnce()>(Option<F>);
impl<F: FnOnce()> Drop for OnDrop<F> {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

/// Answers repeats from the cache, makes concurrent requests for the same new text share one computation, and decides
/// which waiting texts the model works on next.
pub struct Batcher {
    pub backend: Arc<dyn Backend>,
    pub cache: VectorCache,
    tx: mpsc::Sender<Task>,
    inflight: Inflight,
    /// Limits how many long texts are tokenized at once: half the cores, so a burst of documents leaves the rest to the model.
    tokenizers: Arc<Semaphore>,
    /// Limits how many long texts may be waiting to be tokenized, so that part of the queue is bounded as well.
    tokenize_backlog: Arc<Semaphore>,
    /// False once the collector task has ended for any reason (it should only end at shutdown).
    alive: Arc<AtomicBool>,
}

#[derive(Clone, Copy)]
pub struct BatchConfig {
    /// Batch mode: most texts in one batch.
    pub max_batch_size: usize,
    /// Batch mode only: extra time to wait for more texts before starting a batch. 0 starts as soon as the model is free.
    pub max_wait: Duration,
    /// false (the default): questions run in arrival order, ahead of documents, which run shortest first. true: whatever is waiting runs as
    /// one padded batch.
    pub batch: bool,
    /// A text that has waited this long goes next whatever its length.
    pub max_starve: Duration,
    /// Cache: treat texts that differ only in case, spacing or end punctuation as the same text.
    pub cache_loose: bool,
    /// Texts of at most this many tokens count as short (questions): they may use a fast lane and are grouped with each other.
    pub short_tokens: usize,
    /// Most short texts run together as one batch in the main lane. 1: each alone.
    pub group_short: usize,
    /// Most long texts run together as one batch in the main lane. 1: each alone.
    pub group_long: usize,
    /// Texts allowed to wait for the model. More than this is refused with "overloaded" instead of queueing without limit.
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

/// True if nobody is waiting for `key` any more (every caller timed out or disconnected). Its entry is then removed, so a
/// later request for the same text starts afresh.
fn abandoned(inflight: &Inflight, key: &str) -> bool {
    let mut map = lock(inflight);
    match map.get_mut(key) {
        Some(waiters) => {
            waiters.retain(|w| !w.is_closed());
            if waiters.is_empty() {
                map.remove(key);
                true
            } else {
                false
            }
        }
        None => true,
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
async fn run_group(backend: &Arc<dyn Backend>, cache: &VectorCache, inflight: &Inflight, group: Vec<Task>, lane: usize) {
    let mut keys = Vec::with_capacity(group.len());
    let mut inputs = Vec::with_capacity(group.len());
    for t in group {
        keys.push((t.key, t.cache_key));
        inputs.push(t.tokens);
    }
    // If anything below panics, the callers of this group are still answered: a key left behind with no task would make
    // every later request for that text wait for nothing.
    let mut unanswered = OnDrop(Some({
        let (inflight, names) = (inflight.clone(), keys.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>());
        move || {
            for k in names {
                finish(&inflight, &k, &Err(EmbedError::Backend("the embedding task crashed".into())));
            }
        }
    }));
    // A panic in the backend call must not end this task with callers still waiting: it becomes an error for them.
    let result = match AssertUnwindSafe(backend.embed_in_lane(lane, inputs)).catch_unwind().await {
        Ok(Ok(v)) if v.len() == keys.len() => Ok(v),
        Ok(Ok(v)) => Err(EmbedError::Backend(format!("backend returned {} results for {} texts", v.len(), keys.len()))),
        Ok(Err(e)) => Err(e),
        Err(_) => Err(EmbedError::Backend("the embedding call crashed".into())),
    };
    match result {
        Ok(vectors) => {
            for ((key, cache_key), e) in keys.into_iter().zip(vectors) {
                let entry = Entry { vector: Arc::new(e.vector), tokens: e.tokens, truncated: e.truncated };
                cache.insert(cache_key, entry.clone()).await;
                finish(inflight, &key, &Ok(entry));
            }
        }
        Err(e) => {
            // a failure is told to the callers and never cached
            tracing::error!("embedding failed: {e}");
            for (key, _) in keys {
                finish(inflight, &key, &Err(e.clone()));
            }
        }
    }
    // everyone has been answered
    unanswered.0 = None;
}

/// The text to start next, by its place in `pending`: the question that has waited longest, or, when no question is
/// waiting, the shortest document. Questions go in arrival order because they are all about the same size: letting the
/// shorter ones overtake gains little and, under steady load, keeps the longer ones waiting many times longer than the rest.
/// Documents go shortest first, which gets the most texts answered soonest; `max_starve` bounds how long one can be overtaken.
fn next_index(pending: &[Task], cfg: &BatchConfig, questions_only: bool) -> Option<usize> {
    let question = pending.iter().enumerate().filter(|(_, t)| t.tokens.ids.len() <= cfg.short_tokens).min_by_key(|(_, t)| t.queued).map(|(i, _)| i);
    if question.is_some() || questions_only {
        return question;
    }
    pending.iter().enumerate().min_by_key(|(_, t)| t.tokens.ids.len()).map(|(i, _)| i)
}

/// Take the next texts to run from `pending` (which must not be empty). A text that has waited `max_starve` goes first
/// whatever it is. Otherwise questions (texts of at most `short_tokens` tokens) go before documents, see [`next_index`].
/// Up to `group_short` questions, or `group_long` documents, that are waiting together go as one group; a question is
/// never grouped with a document.
fn take_group(pending: &mut Vec<Task>, cfg: &BatchConfig) -> Vec<Task> {
    let now = Instant::now();
    let oldest = pending.iter().enumerate().min_by_key(|(_, t)| t.queued).map(|(i, t)| (i, now.duration_since(t.queued)));
    let next = match oldest {
        Some((i, waited)) if waited >= cfg.max_starve => i,
        _ => next_index(pending, cfg, false).unwrap_or(0),
    };
    let first = pending.swap_remove(next);
    let short = first.tokens.ids.len() <= cfg.short_tokens;
    let limit = if short { cfg.group_short.max(1) } else { cfg.group_long.max(1) };
    let mut group = vec![first];
    while group.len() < limit {
        let more = if short {
            next_index(pending, cfg, true)
        } else {
            pending.iter().enumerate().filter(|(_, t)| t.tokens.ids.len() > cfg.short_tokens).min_by_key(|(_, t)| t.tokens.ids.len()).map(|(i, _)| i)
        };
        match more {
            Some(i) => group.push(pending.swap_remove(i)),
            None => break,
        }
    }
    group
}

/// Put a tokenized text in the queue, or tell everyone waiting for it why it cannot be embedded.
fn enqueue(tx: &mpsc::Sender<Task>, inflight: &Inflight, key: String, cache_key: String, tokens: Result<Tokens, EmbedError>, queued: Instant) {
    let err = match tokens {
        Ok(tokens) => match tx.try_send(Task { key: key.clone(), cache_key, tokens, queued }) {
            Ok(()) => return,
            Err(mpsc::error::TrySendError::Full(_)) => EmbedError::Overloaded("too many texts are waiting; retry shortly".into()),
            Err(mpsc::error::TrySendError::Closed(_)) => EmbedError::Unavailable("the batching queue is closed".into()),
        },
        Err(e) => e,
    };
    finish(inflight, &key, &Err(err));
}

impl Batcher {
    pub fn new(backend: Arc<dyn Backend>, cfg: BatchConfig) -> Self {
        // The collector keeps its own list of waiting texts, whole, so that it can always pick the shortest (a question that
        // arrives behind hundreds of documents is still seen at once). When that list holds `queue_depth` texts it stops
        // receiving; the channel, which must be able to take one request's worth of texts in a single step, then fills as
        // well, and `submit` refuses (503). So at most twice `queue_depth` texts wait.
        let depth = cfg.queue_depth.max(1);
        let (tx, mut rx) = mpsc::channel::<Task>(depth);
        let cache = VectorCache::new(&backend.spec().id, cfg.cache_capacity, cfg.cache_ttl_secs).loose(cfg.cache_loose);
        let inflight: Inflight = Arc::default();
        let alive = Arc::new(AtomicBool::new(true));

        let (b, c, f, a) = (backend.clone(), cache.clone(), inflight.clone(), alive.clone());
        tokio::spawn(async move {
            let _guard = AliveGuard(a);
            // texts accepted and not yet started
            let mut pending: Vec<Task> = Vec::new();
            // the main lane runs one group at a time
            let main_busy = Arc::new(AtomicBool::new(false));
            // extra copies of the model, kept for short texts: the lane numbers that are free
            let fast: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(if cfg.batch { vec![] } else { (1..b.lanes()).rev().collect() }));
            // told whenever a group finishes, so the loop looks again for work it can start
            let freed = Arc::new(Notify::new());
            let mut open = true;
            loop {
                if pending.is_empty() {
                    if !open {
                        break;
                    }
                    match rx.recv().await {
                        Some(t) => pending.push(t),
                        None => break,
                    }
                }
                while pending.len() < depth {
                    match rx.try_recv() {
                        Ok(t) => pending.push(t),
                        Err(_) => break,
                    }
                }
                let main_free = !main_busy.load(Ordering::SeqCst);
                // a fast lane only matters if there is a short text for it
                let fast_free = !fast.lock().unwrap_or_else(|p| p.into_inner()).is_empty() && pending.iter().any(|t| t.tokens.ids.len() <= cfg.short_tokens);
                if main_free || fast_free {
                    // A text whose callers have all timed out or disconnected is not worth the model's time: under
                    // overload, computing abandoned work is what stops a server from ever catching up. (Checked only
                    // when something can start, so a burst of arrivals does not rescan the list each time.)
                    pending.retain(|t| !abandoned(&f, &t.key));
                    if pending.is_empty() {
                        continue;
                    }
                }

                let mut started = false;
                if main_free {
                    main_busy.store(true, Ordering::SeqCst);
                    let group: Vec<Task> = if cfg.batch {
                        // everything that is waiting goes together as one padded batch
                        if !cfg.max_wait.is_zero() {
                            let deadline = Instant::now() + cfg.max_wait;
                            while pending.len() < cfg.max_batch_size {
                                match tokio::time::timeout_at(deadline, rx.recv()).await {
                                    Ok(Some(t)) => pending.push(t),
                                    _ => break,
                                }
                            }
                        }
                        let take = pending.len().min(cfg.max_batch_size.max(1));
                        pending.drain(..take).collect()
                    } else {
                        // Questions before documents, so a question is not kept waiting behind a document. With several
                        // threads, texts of the same kind that are waiting together go as one batch, which uses the
                        // threads better; a question is never batched with a document.
                        take_group(&mut pending, &cfg)
                    };
                    let (b, c, f, freed, main_busy) = (b.clone(), c.clone(), f.clone(), freed.clone(), main_busy.clone());
                    tokio::spawn(async move {
                        let _lane = OnDrop(Some(move || {
                            main_busy.store(false, Ordering::SeqCst);
                            freed.notify_one();
                        }));
                        let started = Instant::now();
                        let texts = group.len();
                        run_group(&b, &c, &f, group, 0).await;
                        tracing::debug!(texts, ms = started.elapsed().as_secs_f64() * 1000.0, "main lane ran a group");
                    });
                    started = true;
                }
                // the fast lanes: while the main lane is busy, short texts run beside it (and beside each other)
                while let Some(i) = next_index(&pending, &cfg, true) {
                    let Some(lane) = fast.lock().unwrap_or_else(|p| p.into_inner()).pop() else { break };
                    let task = pending.swap_remove(i);
                    let (b, c, f, freed, fast) = (b.clone(), c.clone(), f.clone(), freed.clone(), fast.clone());
                    tokio::spawn(async move {
                        let _lane = OnDrop(Some(move || {
                            fast.lock().unwrap_or_else(|p| p.into_inner()).push(lane);
                            freed.notify_one();
                        }));
                        run_group(&b, &c, &f, vec![task], lane).await;
                    });
                    started = true;
                }
                if !started {
                    // every lane is busy: wait for one to finish, or for another text if there is room for it
                    tokio::select! {
                        _ = freed.notified() => {}
                        t = rx.recv(), if open && pending.len() < depth => match t {
                            Some(t) => pending.push(t),
                            None => open = false,
                        },
                    }
                }
            }
            // the queue is closed for good: nobody may be left waiting
            for t in pending.drain(..) {
                finish(&f, &t.key, &Err(EmbedError::Unavailable("the batching task is stopping".into())));
            }
        });
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let tokenizers = Arc::new(Semaphore::new((cores / 2).max(1)));
        let tokenize_backlog = Arc::new(Semaphore::new(depth));
        Self { backend, cache, tx, inflight, tokenizers, tokenize_backlog, alive }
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
        // Someone may already be computing this text: join them. (A text that is cut gives a different vector from the same
        // text refused, so the two kinds of caller do not share.)
        let key = format!("{}{cache_key}", u8::from(truncate));
        let (tx, rx) = oneshot::channel();
        let first = {
            let mut map = lock(&self.inflight);
            let slot = map.entry(key.clone()).or_default();
            slot.push(tx);
            slot.len() == 1
        };
        if first {
            let queued = Instant::now();
            let overloaded = || EmbedError::Overloaded("too many texts are waiting; retry shortly".into());
            if self.tx.capacity() == 0 {
                // refused before any work is done for it: an overloaded server must shed load cheaply
                finish(&self.inflight, &key, &Err(overloaded()));
            } else if text.len() <= 2048 {
                // Tokenize before queueing: a text that is too long is refused now instead of after waiting for the model,
                // the model's thread never spends time on tokenizing, and the queue is ordered by real length. A short
                // text takes a fraction of a millisecond, so it is done here. A panic in the tokenizer becomes an error
                // for this text, like any other failure.
                let tokens = std::panic::catch_unwind(AssertUnwindSafe(|| self.backend.tokenize(&text, truncate)))
                    .unwrap_or_else(|_| Err(EmbedError::Backend("the tokenizer crashed on this text".into())));
                enqueue(&self.tx, &self.inflight, key, cache_key, tokens, queued);
            } else if let Ok(slot) = self.tokenize_backlog.clone().try_acquire_owned() {
                // A long text is tokenized off the async threads, a few at a time. It is done in its own task so that
                // a caller who goes away in the middle cannot leave the others who joined this text waiting.
                let (backend, tx, inflight, limit) = (self.backend.clone(), self.tx.clone(), self.inflight.clone(), self.tokenizers.clone());
                tokio::spawn(async move {
                    let _slot = slot;
                    let tokens = match limit.acquire_owned().await {
                        // by now the queue may have filled, or every caller may have given up: do not tokenize for nothing
                        Ok(_permit) if tx.capacity() == 0 => Err(EmbedError::Overloaded("too many texts are waiting; retry shortly".into())),
                        Ok(_permit) if abandoned(&inflight, &key) => return,
                        Ok(_permit) => tokio::task::spawn_blocking(move || backend.tokenize(&text, truncate))
                            .await
                            .unwrap_or_else(|e| Err(EmbedError::Backend(format!("the tokenizer task failed: {e}")))),
                        Err(_) => Err(EmbedError::Unavailable("the server is stopping".into())),
                    };
                    enqueue(&tx, &inflight, key, cache_key, tokens, queued);
                });
            } else {
                finish(&self.inflight, &key, &Err(overloaded()));
            }
        }
        rx.await.map_err(|_| EmbedError::Unavailable("the embedding task was dropped".into()))?
    }
}
