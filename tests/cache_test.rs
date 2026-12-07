//! The cache file: results survive a restart, and a damaged or foreign file is never trusted.
use omni_embeddings::cache::{Entry, VectorCache};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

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

/// Insert `n` entries and wait until the writer has put them in the file.
async fn fill(cache: &VectorCache, path: &PathBuf, from: usize, n: usize) {
    let before = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    for i in from..from + n {
        cache.insert(cache.key(&format!("text {i}")), entry(i as f32)).await;
    }
    let want = before + (n * (64 + 4 + 1 + 4 * DIM)) as u64;
    for _ in 0..200 {
        if std::fs::metadata(path).map(|m| m.len()).unwrap_or(0) >= want {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the cache file was not written");
}

#[tokio::test]
async fn results_survive_a_restart() {
    let path = file("restart");
    let a = VectorCache::new("m", 100, 0);
    assert_eq!(a.restore(path.clone(), "model-file-1", DIM).await, 0);
    fill(&a, &path, 0, 5).await;

    let b = VectorCache::new("m", 100, 0);
    assert_eq!(b.restore(path.clone(), "model-file-1", DIM).await, 5);
    let got = b.get(&b.key("  text 3 ")).await.expect("restored, and found whatever the surrounding whitespace");
    assert_eq!(*got.vector, vec![3.0, 4.0, 5.0, 6.0]);
    assert_eq!((got.tokens, got.truncated), (3, true));
    // and it keeps appending after a restore
    fill(&b, &path, 5, 2).await;
    let c = VectorCache::new("m", 100, 0);
    assert_eq!(c.restore(path, "model-file-1", DIM).await, 7);
}

#[tokio::test]
async fn a_file_for_another_model_or_size_is_ignored_and_replaced() {
    let path = file("foreign");
    let a = VectorCache::new("m", 100, 0);
    a.restore(path.clone(), "model-file-1", DIM).await;
    fill(&a, &path, 0, 3).await;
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
    fill(&a, &path, 0, 4).await;
    let len = std::fs::metadata(&path).unwrap().len();
    let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    f.set_len(len - 7).unwrap(); // the process died while writing the fourth record
    let b = VectorCache::new("m", 100, 0);
    assert_eq!(b.restore(path.clone(), "f", DIM).await, 3);
    assert!(b.get(&b.key("text 3")).await.is_none());
    // the torn tail was removed, so new records line up again
    fill(&b, &path, 10, 1).await;
    assert_eq!(VectorCache::new("m", 100, 0).restore(path, "f", DIM).await, 4);
}

#[tokio::test]
async fn only_the_newest_entries_up_to_the_capacity_are_loaded() {
    let path = file("capacity");
    let a = VectorCache::new("m", 100, 0);
    a.restore(path.clone(), "f", DIM).await;
    fill(&a, &path, 0, 10).await;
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
