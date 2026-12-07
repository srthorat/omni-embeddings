use moka::future::Cache;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::sync::mpsc;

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
    writer: Arc<OnceLock<mpsc::Sender<(String, Entry)>>>,
}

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

/// Replace the file with exactly these entries (written beside it first, then renamed, so a crash never leaves half a file).
fn rewrite_file(path: &Path, fingerprint: &str, dim: usize, entries: &[(String, Entry)]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    {
        let mut out = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        out.write_all(&header(fingerprint, dim))?;
        for (k, e) in entries {
            if e.vector.len() == dim && k.len() == KEY_LEN {
                write_record(&mut out, k, e)?;
            }
        }
        out.flush()?;
    }
    std::fs::rename(&tmp, path)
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
        if let Some(w) = self.writer.get() {
            // best effort: if the writer is behind, this entry is simply not kept across a restart
            let _ = w.try_send((key.clone(), entry.clone()));
        }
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

        let (tx, mut rx) = mpsc::channel::<(String, Entry)>(4096);
        if self.writer.set(tx).is_err() {
            return loaded; // already restored once
        }
        let (cache, fp, cap) = (self.cache.clone(), fingerprint.to_string(), self.capacity as usize);
        tokio::spawn(async move {
            while let Some(first) = rx.recv().await {
                let mut batch = vec![first];
                while let Ok(more) = rx.try_recv() {
                    batch.push(more);
                }
                on_disk += batch.len();
                // The file only grows by appending. Once it holds twice what the cache may keep, write it afresh from the cache.
                let compact = on_disk > cap.saturating_mul(2).max(1024);
                let snapshot: Vec<(String, Entry)> = if compact { cache.iter().map(|(k, v)| (k.as_ref().clone(), v)).collect() } else { vec![] };
                let (p, fp) = (path.clone(), fp.clone());
                let written = tokio::task::spawn_blocking(move || -> std::io::Result<usize> {
                    if compact {
                        rewrite_file(&p, &fp, dim, &snapshot)?;
                        return Ok(snapshot.len());
                    }
                    let mut out = std::io::BufWriter::new(std::fs::OpenOptions::new().append(true).open(&p)?);
                    for (k, e) in &batch {
                        if e.vector.len() == dim && k.len() == KEY_LEN {
                            write_record(&mut out, k, e)?;
                        }
                    }
                    out.flush()?;
                    Ok(0)
                })
                .await;
                match written {
                    Ok(Ok(n)) if compact => on_disk = n,
                    Ok(Ok(_)) => {}
                    Ok(Err(e)) => {
                        tracing::warn!("cannot write the cache file {} ({e}); new results are kept in memory only", path.display());
                        break;
                    }
                    Err(e) => {
                        tracing::warn!("cache writer failed ({e}); new results are kept in memory only");
                        break;
                    }
                }
            }
        });
        loaded
    }
}
