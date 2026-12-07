use omni_embeddings::download::{ensure_model_files, ModelFilesError};
use std::path::PathBuf;

fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("omni-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[tokio::test]
async fn offline_with_nothing_downloaded_is_a_clear_error() {
    let d = temp_dir("offline");
    let err = ensure_model_files(&d, true).await.unwrap_err();
    assert!(matches!(err, ModelFilesError::MissingOffline(_)), "{err}");
    assert!(err.to_string().contains("--offline"));
    let _ = std::fs::remove_dir_all(&d);
}

#[tokio::test]
async fn a_file_with_the_wrong_checksum_is_refused_not_used() {
    let d = temp_dir("checksum");
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("config.json"), b"{\"tampered\": true}").unwrap();
    let err = ensure_model_files(&d, true).await.unwrap_err();
    assert!(matches!(err, ModelFilesError::Checksum { .. }), "{err}");
    assert!(err.to_string().contains("config.json"));
    let _ = std::fs::remove_dir_all(&d);
}

#[tokio::test]
async fn a_leftover_partial_download_is_ignored() {
    let d = temp_dir("part");
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("config.json.part"), b"half a file").unwrap();
    // offline and nothing real on disk: still the "missing" error, and the partial file is gone
    let err = ensure_model_files(&d, true).await.unwrap_err();
    assert!(matches!(err, ModelFilesError::MissingOffline(_)), "{err}");
    assert!(!d.join("config.json.part").exists());
    let _ = std::fs::remove_dir_all(&d);
}
