//! The cache file: results survive a restart, and a damaged or foreign file is never trusted.
use omni_embeddings::cache::{Entry, VectorCache};
use std::path::PathBuf;
use std::sync::Arc;

const DIM: usize = 4;

fn file(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("omni-cache-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir.join("vectors.bin")
}

fn entry(seed: f32) -> Entry {
    Entry { vector: Arc::new(vec![seed, seed + 1.0, seed + 2.0, seed + 3.0]), tokens: seed as usize, truncated: seed as usize % 2 == 1 }
}

/// Insert `n` entries, without waiting for the writer.
async fn fill(cache: &VectorCache, from: usize, n: usize) {
    for i in from..from + n {
        cache.insert(cache.key(&format!("text {i}")), entry(i as f32)).await;
    }
}

#[tokio::test]
async fn results_survive_a_restart() {
    let path = file("restart");
    let a = VectorCache::new("m", 100, 0);
    assert_eq!(a.restore(path.clone(), "model-file-1", DIM).await, 0);
    fill(&a, 0, 5).await;
    a.close().await;

    let b = VectorCache::new("m", 100, 0);
    assert_eq!(b.restore(path.clone(), "model-file-1", DIM).await, 5);
    let got = b.get(&b.key("  text 3 ")).await.expect("restored, and found whatever the surrounding whitespace");
    assert_eq!(*got.vector, vec![3.0, 4.0, 5.0, 6.0]);
    assert_eq!((got.tokens, got.truncated), (3, true));
    // and it keeps appending after a restore
    fill(&b, 5, 2).await;
    b.close().await;
    let c = VectorCache::new("m", 100, 0);
    assert_eq!(c.restore(path, "model-file-1", DIM).await, 7);
}

#[tokio::test]
async fn a_file_for_another_model_or_size_is_ignored_and_replaced() {
    let path = file("foreign");
    let a = VectorCache::new("m", 100, 0);
    a.restore(path.clone(), "model-file-1", DIM).await;
    fill(&a, 0, 3).await;
    a.close().await;
    assert_eq!(VectorCache::new("m", 100, 0).restore(path.clone(), "model-file-2", DIM).await, 0, "another model file");
    assert_eq!(VectorCache::new("m", 100, 0).restore(path.clone(), "model-file-2", DIM).await, 0, "and the old entries are gone");
    std::fs::write(&path, b"not a cache file at all").unwrap();
    assert_eq!(VectorCache::new("m", 100, 0).restore(path.clone(), "model-file-2", DIM).await, 0, "garbage");
    assert_eq!(VectorCache::new("m", 100, 0).restore(path, "model-file-2", DIM + 1).await, 0, "another vector size");
}

#[tokio::test]
async fn a_half_written_last_record_is_dropped() {
    let path = file("torn");
    let a = VectorCache::new("m", 100, 0);
    a.restore(path.clone(), "f", DIM).await;
    fill(&a, 0, 4).await;
    a.close().await;
    let len = std::fs::metadata(&path).unwrap().len();
    let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    f.set_len(len - 7).unwrap(); // the process died while writing the fourth record
    let b = VectorCache::new("m", 100, 0);
    assert_eq!(b.restore(path.clone(), "f", DIM).await, 3);
    assert!(b.get(&b.key("text 3")).await.is_none());
    // the torn tail was removed, so new records line up again
    fill(&b, 10, 1).await;
    b.close().await;
    assert_eq!(VectorCache::new("m", 100, 0).restore(path, "f", DIM).await, 4);
}

#[tokio::test]
async fn only_the_newest_entries_up_to_the_capacity_are_loaded() {
    let path = file("capacity");
    let a = VectorCache::new("m", 100, 0);
    a.restore(path.clone(), "f", DIM).await;
    fill(&a, 0, 10).await;
    a.close().await;
    let small = VectorCache::new("m", 4, 0);
    assert_eq!(small.restore(path.clone(), "f", DIM).await, 4);
    assert!(small.get(&small.key("text 9")).await.is_some());
    assert!(small.get(&small.key("text 0")).await.is_none());
}

#[tokio::test]
async fn an_unusable_path_leaves_the_cache_working_in_memory() {
    let c = VectorCache::new("m", 10, 0);
    assert_eq!(c.restore(PathBuf::from("/proc/definitely/not/writable/vectors.bin"), "f", DIM).await, 0);
    c.insert(c.key("x"), entry(1.0)).await;
    assert!(c.get(&c.key("x")).await.is_some());
}

#[tokio::test]
async fn close_writes_everything_that_was_queued() {
    let path = file("close");
    let a = VectorCache::new("m", 10_000, 0);
    a.restore(path.clone(), "f", DIM).await;
    // no sleeping or polling: `close` alone must get every queued entry into the file, and say that it did
    fill(&a, 0, 3000).await;
    assert!(a.close().await, "the file holds everything");
    assert!(!a.close().await, "a second close has nothing to do");
    assert_eq!(a.dropped(), 0);
    assert_eq!(std::fs::metadata(&path).unwrap().len(), (8 + 4 + 32 + 3000 * (64 + 4 + 1 + 4 * DIM)) as u64);

    let b = VectorCache::new("m", 10_000, 0);
    assert_eq!(b.restore(path, "f", DIM).await, 3000);
    for i in [0, 1, 1499, 2999] {
        let got = b.get(&b.key(&format!("text {i}"))).await.expect("written by close");
        assert_eq!(got.vector[0], i as f32);
    }
}

#[tokio::test]
async fn close_survives_a_compaction_of_the_file() {
    let path = file("compact");
    // capacity 100: the file is written afresh from the cache once it holds more than 1024 records
    let a = VectorCache::new("m", 100, 0);
    a.restore(path.clone(), "f", DIM).await;
    for round in 0..30 {
        fill(&a, round * 100, 100).await;
        tokio::task::yield_now().await; // let the writer take several batches
    }
    a.close().await;
    // whole records only, and fewer than were inserted: the file was written afresh at least once
    let body = std::fs::metadata(&path).unwrap().len() as usize - (8 + 4 + 32);
    let record = 64 + 4 + 1 + 4 * DIM;
    assert_eq!(body % record, 0);
    assert!(body / record < 3000, "{} records", body / record);
    let b = VectorCache::new("m", 100, 0);
    let loaded = b.restore(path, "f", DIM).await;
    assert!(loaded > 0 && loaded <= 100, "{loaded}");
}

#[tokio::test]
async fn close_without_a_file_and_close_twice_do_nothing() {
    let plain = VectorCache::new("m", 10, 0);
    plain.close().await;
    plain.close().await;

    let path = file("twice");
    let a = VectorCache::new("m", 10, 0);
    a.restore(path.clone(), "f", DIM).await;
    fill(&a, 0, 2).await;
    a.close().await;
    a.close().await;
    a.clone().close().await;
    assert_eq!(VectorCache::new("m", 10, 0).restore(path, "f", DIM).await, 2);
}

#[tokio::test]
async fn an_insert_after_close_is_served_from_memory() {
    let path = file("after-close");
    let a = VectorCache::new("m", 10, 0);
    a.restore(path.clone(), "f", DIM).await;
    fill(&a, 0, 1).await;
    a.close().await;
    fill(&a, 1, 1).await;
    assert_eq!(*a.get(&a.key("text 1")).await.expect("in memory").vector, vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(a.dropped(), 0, "not counted as a stalled disk");
    // and it did not reach the file
    assert_eq!(VectorCache::new("m", 10, 0).restore(path, "f", DIM).await, 1);
}
