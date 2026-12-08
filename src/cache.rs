use moka::future::Cache;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};

use crate::model::clean;

/// One cached result: the raw vector and the token count.
#[derive(Clone)]
pub struct Entry {
    pub vector: Arc<Vec<f32>>,
    pub tokens: usize,
    /// The text was longer than the model's context and was cut. A caller that did not allow cutting must not get this vector.
    pub truncated: bool,
}

/// W-TinyLFU cache of results, keyed by the model and the text (without surrounding whitespace, which the model ignores).
/// It can be kept in a file, so a restart or a re-index of unchanged text costs nothing.
#[derive(Clone)]
pub struct VectorCache {
    cache: Cache<String, Entry>,
    model_id: Arc<str>,
    capacity: u64,
    loose: bool,
    hits: Arc<AtomicU64>,
    misses: Arc<AtomicU64>,
    /// Set once `restore` has run: new entries are sent here to be appended to the file.
    writer: Arc<OnceLock<mpsc::Sender<Msg>>>,
    /// Entries that could not be queued for the file because the disk had stalled.
    dropped: Arc<AtomicU64>,
    /// The file writer gave up after a write error.
    writer_failed: Arc<std::sync::atomic::AtomicBool>,
}

/// The writer stops after a write error (so the file stays record-aligned). Count what it will now never write: the batch
/// that failed and everything still queued. Later inserts are counted by `insert`.
async fn give_up(failed: &std::sync::atomic::AtomicBool, dropped: &AtomicU64, in_batch: u64, rx: &mut mpsc::Receiver<Msg>) {
    failed.store(true, Ordering::Relaxed);
    rx.close();
    let mut lost = in_batch;
    while let Some(msg) = rx.recv().await {
        if matches!(msg, Msg::Record(..)) {
            lost += 1;
        }
    }
    dropped.fetch_add(lost, Ordering::Relaxed);
}

/// What the file writer is sent.
enum Msg {
    Record(String, Entry),
    /// Write what is queued, sync the file, answer, and stop.
    Close(oneshot::Sender<()>),
}

/// Entries that may wait for the file writer. Appending a record takes far less time than computing it, so the queue only
/// fills when the disk has stalled. Waiting for room would then hold up every request, and a queue without a limit would
/// grow until memory ran out, so past this many (about 64 MB of bge-m3 vectors) an entry is kept in memory only, and that
/// is counted and logged.
const WRITER_QUEUE: usize = 16_384;
/// Appended records are synced to disk at most this often, and when the cache is closed.
const SYNC_EVERY: Duration = Duration::from_secs(5);

const MAGIC: &[u8; 8] = b"OMNIVEC1";
const KEY_LEN: usize = 64; // hex SHA-256
const HEADER_LEN: usize = 8 + 4 + 32;

fn header(fingerprint: &str, dim: usize) -> Vec<u8> {
    let mut h = Vec::with_capacity(HEADER_LEN);
    h.extend_from_slice(MAGIC);
    h.extend_from_slice(&(dim as u32).to_le_bytes());
    h.extend_from_slice(&Sha256::digest(fingerprint.as_bytes()));
    h
}

fn record_len(dim: usize) -> usize {
    KEY_LEN + 4 + 1 + 4 * dim
}

fn write_record(out: &mut impl Write, key: &str, e: &Entry) -> std::io::Result<()> {
    out.write_all(key.as_bytes())?;
    out.write_all(&(e.tokens as u32).to_le_bytes())?;
    out.write_all(&[u8::from(e.truncated)])?;
    for x in e.vector.iter() {
        out.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

/// Read every whole record of a cache file. A missing file, a file for another model or size, or a damaged header gives
/// nothing; a half-written last record (the process died mid-write) is ignored.
fn read_file(path: &Path, fingerprint: &str, dim: usize) -> Vec<(String, Entry)> {
    let Ok(mut f) = std::fs::File::open(path) else { return vec![] };
    let mut head = vec![0u8; HEADER_LEN];
    if f.read_exact(&mut head).is_err() || head != header(fingerprint, dim) {
        return vec![];
    }
    let mut out = Vec::new();
    let mut rec = vec![0u8; record_len(dim)];
    while f.read_exact(&mut rec).is_ok() {
        let Ok(key) = std::str::from_utf8(&rec[..KEY_LEN]) else { break };
        if !key.bytes().all(|b| b.is_ascii_hexdigit()) {
            break;
        }
        let tokens = u32::from_le_bytes([rec[KEY_LEN], rec[KEY_LEN + 1], rec[KEY_LEN + 2], rec[KEY_LEN + 3]]) as usize;
        let truncated = rec[KEY_LEN + 4] != 0;
        let vector: Vec<f32> = rec[KEY_LEN + 5..].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        if vector.iter().any(|x| !x.is_finite()) {
            continue;
        }
        out.push((key.to_string(), Entry { vector: Arc::new(vector), tokens, truncated }));
    }
    out
}

/// Replace the file with exactly these entries (written beside it first, synced, then renamed, so a crash or a power cut
/// never leaves half a file).
fn rewrite_file(path: &Path, fingerprint: &str, dim: usize, entries: &[(String, Entry)]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    {
        let file = std::fs::File::create(&tmp)?;
        let mut out = std::io::BufWriter::new(&file);
        out.write_all(&header(fingerprint, dim))?;
        for (k, e) in entries {
            if e.vector.len() == dim && k.len() == KEY_LEN {
                write_record(&mut out, k, e)?;
            }
        }
        out.flush()?;
        drop(out);
        // without this the rename can reach the disk before the data, and a power cut leaves an empty file
        file.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    #[cfg(unix)]
    {
        // make the rename itself durable; not every file system can sync a directory, so a failure here is not an error
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let _ = std::fs::File::open(parent).and_then(|d| d.sync_all());
    }
    Ok(())
}

/// Append these entries to the file; with `sync`, also make sure everything appended so far is on the disk.
fn append_file(path: &Path, dim: usize, batch: &[(String, Entry)], sync: bool) -> std::io::Result<()> {
    let file = std::fs::OpenOptions::new().append(true).open(path)?;
    let mut out = std::io::BufWriter::new(&file);
    for (k, e) in batch {
        if e.vector.len() == dim && k.len() == KEY_LEN {
            write_record(&mut out, k, e)?;
        }
    }
    out.flush()?;
    drop(out);
    if sync {
        file.sync_all()?;
    }
    Ok(())
}

fn sort(msg: Msg, batch: &mut Vec<(String, Entry)>, closers: &mut Vec<oneshot::Sender<()>>) {
    match msg {
        Msg::Record(k, e) => batch.push((k, e)),
        Msg::Close(ack) => closers.push(ack),
    }
}

impl VectorCache {
    /// `ttl_secs` is how long an unused entry is kept; 0 keeps entries until the cache is full.
    pub fn new(model_id: &str, capacity: u64, ttl_secs: u64) -> Self {
        let mut builder = Cache::builder().max_capacity(capacity);
        if ttl_secs > 0 {
            builder = builder.time_to_idle(Duration::from_secs(ttl_secs));
        }
        Self {
            cache: builder.build(),
            model_id: model_id.into(),
            capacity,
            loose: false,
            hits: Arc::new(AtomicU64::new(0)),
            misses: Arc::new(AtomicU64::new(0)),
            writer: Arc::new(OnceLock::new()),
            dropped: Arc::new(AtomicU64::new(0)),
            writer_failed: Arc::default(),
        }
    }

    /// Loose matching: texts that differ only in letter case, runs of whitespace or punctuation at the ends share one entry
    /// ("What are your hours?" and "what are your hours"). The answer is then the vector of whichever wording came first,
    /// which is a close approximation, not the exact vector of the new wording. Off unless asked for.
    pub fn loose(mut self, on: bool) -> Self {
        self.loose = on;
        self
    }

    pub fn key(&self, text: &str) -> String {
        let mut h = Sha256::new();
        h.update(self.model_id.as_bytes());
        h.update([0]);
        if self.loose {
            const ENDS: &[char] = &['?', '!', '.', ',', ';', ':', '"', '\'', '।', '॥', '…', ' '];
            let folded = clean(text).to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ");
            h.update([1]);
            h.update(folded.trim_matches(ENDS).as_bytes());
        } else {
            h.update(clean(text).as_bytes());
        }
        format!("{:x}", h.finalize())
    }

    pub async fn get(&self, key: &str) -> Option<Entry> {
        let found = self.cache.get(key).await;
        let counter = if found.is_some() { &self.hits } else { &self.misses };
        counter.fetch_add(1, Ordering::Relaxed);
        found
    }

    pub async fn insert(&self, key: String, entry: Entry) {
        // memory first: when the writer rewrites the file from the cache, an entry it was sent must already be there
        self.cache.insert(key.clone(), entry.clone()).await;
        if let Some(w) = self.writer.get() {
            match w.try_send(Msg::Record(key, entry)) {
                Ok(()) => {}
                // see WRITER_QUEUE: the disk has stalled, and a request must not wait for it
                Err(mpsc::error::TrySendError::Full(_)) => {
                    let n = self.dropped.fetch_add(1, Ordering::Relaxed) + 1;
                    // 1, 2, 4, 8, ...: enough to be seen without filling the log
                    if n.is_power_of_two() {
                        tracing::warn!("the cache file writer is {WRITER_QUEUE} results behind; {n} results so far are cached in memory only");
                    }
                }
                // After `close` this is expected. After a write error the writer has stopped for good (so the file stays
                // record-aligned): the entry is in memory only, and it is counted so /health shows that results are no
                // longer being saved.
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    if self.writer_failed.load(Ordering::Relaxed) {
                        self.dropped.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    }

    /// How many entries were not written to the file: the writer was too far behind (see `WRITER_QUEUE`), or it stopped
    /// after a write error.
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Write everything inserted so far to the file, sync it to disk and stop the writer. Entries inserted afterwards are
    /// kept in memory only. Returns true if the file now holds every result; false without a file, when called again, if
    /// the writer had stopped after a write error, or if any result was dropped because the disk stalled.
    pub async fn close(&self) -> bool {
        let Some(w) = self.writer.get() else { return false };
        let (ack, done) = oneshot::channel();
        // an error on either line means the writer had already stopped (closed before, or it gave up after a write error)
        let written = w.send(Msg::Close(ack)).await.is_ok() && done.await.is_ok();
        // results that were dropped while the disk stalled are not in the file either
        written && self.dropped() == 0
    }

    /// (hits, misses, entries)
    pub fn stats(&self) -> (u64, u64, u64) {
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed), self.cache.entry_count())
    }

    /// Apply pending evictions so `stats` is exact (tests and /health).
    pub async fn sync(&self) {
        self.cache.run_pending_tasks().await;
    }

    /// Load the entries kept in `path` and keep the file up to date from now on. `fingerprint` names the exact model file:
    /// a cache written for another model is ignored and replaced. Returns how many entries were loaded.
    /// Problems with the file are logged and the server runs with an in-memory cache only.
    pub async fn restore(&self, path: PathBuf, fingerprint: &str, dim: usize) -> usize {
        let (p, fp) = (path.clone(), fingerprint.to_string());
        let cap = self.capacity as usize;
        let prepared = tokio::task::spawn_blocking(move || -> std::io::Result<(Vec<(String, Entry)>, usize)> {
            let mut entries = read_file(&p, &fp, dim);
            let on_disk = entries.len();
            // the newest `cap` records win; a file with stale or repeated records is written afresh
            if entries.len() > cap {
                entries.drain(..entries.len() - cap);
            }
            let fresh = !p.exists() || std::fs::metadata(&p).map(|m| m.len() as usize != HEADER_LEN + on_disk * record_len(dim)).unwrap_or(true);
            if fresh || on_disk > cap {
                rewrite_file(&p, &fp, dim, &entries)?;
            }
            let kept = entries.len();
            Ok((entries, kept))
        })
        .await;
        let (entries, mut on_disk) = match prepared {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => {
                tracing::warn!("cache file {} cannot be used ({e}); results are cached in memory only", path.display());
                return 0;
            }
            Err(e) => {
                tracing::warn!("cache file {} cannot be used ({e}); results are cached in memory only", path.display());
                return 0;
            }
        };
        let loaded = entries.len();
        for (k, e) in entries {
            self.cache.insert(k, e).await;
        }

        let (tx, mut rx) = mpsc::channel::<Msg>(WRITER_QUEUE);
        if self.writer.set(tx).is_err() {
            return loaded; // already restored once
        }
        let (cache, fp, cap, failed, dropped) = (self.cache.clone(), fingerprint.to_string(), self.capacity as usize, self.writer_failed.clone(), self.dropped.clone());
        tokio::spawn(async move {
            // appended records not yet synced to disk
            let mut dirty = false;
            let mut sync_due = tokio::time::interval(SYNC_EVERY);
            sync_due.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                // `None` with the channel still open: the sync is due
                let (first, gone) = tokio::select! {
                    msg = rx.recv() => { let gone = msg.is_none(); (msg, gone) }
                    _ = sync_due.tick(), if dirty => (None, false),
                };
                let (mut batch, mut closers) = (vec![], vec![]);
                if let Some(first) = first {
                    sort(first, &mut batch, &mut closers);
                    while let Ok(more) = rx.try_recv() {
                        sort(more, &mut batch, &mut closers);
                    }
                }
                if !closers.is_empty() {
                    // refuse new entries, then take the ones that were sent while this was being decided
                    rx.close();
                    while let Some(more) = rx.recv().await {
                        sort(more, &mut batch, &mut closers);
                    }
                }
                // every handle to the cache is gone, or `close` was called: sync what was appended and stop
                let closing = gone || !closers.is_empty();
                let sync = closing || batch.is_empty();
                if batch.is_empty() && !dirty {
                    if closing {
                        // nothing new since the last sync: the file is already complete
                        for ack in closers {
                            let _ = ack.send(());
                        }
                        break;
                    }
                    continue;
                }
                on_disk += batch.len();
                // The file only grows by appending. Once it holds twice what the cache may keep, write it afresh from the cache.
                let compact = on_disk > cap.saturating_mul(2).max(1024);
                let snapshot: Vec<(String, Entry)> = if compact { cache.iter().map(|(k, v)| (k.as_ref().clone(), v)).collect() } else { vec![] };
                let (p, fp) = (path.clone(), fp.clone());
                let in_batch = batch.len() as u64;
                let written = tokio::task::spawn_blocking(move || -> std::io::Result<usize> {
                    if compact {
                        rewrite_file(&p, &fp, dim, &snapshot)?;
                        return Ok(snapshot.len());
                    }
                    append_file(&p, dim, &batch, sync)?;
                    Ok(0)
                })
                .await;
                match written {
                    Ok(Ok(n)) => {
                        if compact {
                            on_disk = n;
                        }
                        // a rewrite is always synced
                        let was_dirty = dirty;
                        dirty = !(compact || sync);
                        if dirty && !was_dirty {
                            sync_due.reset(); // count the delay from the first unsynced record
                        }
                    }
                    Ok(Err(e)) => {
                        tracing::warn!("cannot write the cache file {} ({e}); new results are kept in memory only until a restart", path.display());
                        give_up(&failed, &dropped, in_batch, &mut rx).await;
                        break;
                    }
                    Err(e) => {
                        tracing::warn!("cache writer failed ({e}); new results are kept in memory only until a restart");
                        give_up(&failed, &dropped, in_batch, &mut rx).await;
                        break;
                    }
                }
                if closing {
                    for ack in closers {
                        let _ = ack.send(());
                    }
                    break;
                }
            }
        });
        loaded
    }
}
