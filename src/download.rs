//! Getting the model files: pinned to one revision of the Hugging Face repo and checked against a known SHA-256,
//! so a corrupted download, a changed upstream file or a tampered file stops the server at start-up instead of serving wrong vectors.
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::AsyncWriteExt;

/// Repo and exact commit the files come from (Xenova's ONNX conversion of BAAI/bge-m3).
pub const REPO: &str = "Xenova/bge-m3";
pub const REVISION: &str = "4de13258303883538bd53b696b452bf8099f0858";

pub struct Artifact {
    /// Path inside the repo.
    pub remote: &'static str,
    /// File name in the model directory.
    pub local: &'static str,
    pub sha256: &'static str,
    pub bytes: u64,
}

pub const MODEL: Artifact = Artifact {
    remote: "onnx/model_int8.onnx",
    local: "model_int8.onnx",
    sha256: "a206e10e995aa2a833924bcd725ba5dd6c3425cd34bac3cf2b5677cd2a1c51d6",
    bytes: 568_456_694,
};
pub const TOKENIZER: Artifact = Artifact {
    remote: "tokenizer.json",
    local: "tokenizer.json",
    sha256: "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790",
    bytes: 0,
};
pub const CONFIG: Artifact = Artifact {
    remote: "config.json",
    local: "config.json",
    sha256: "734a79bf12d388c1467a4e3ab625f45de7f6906cffcfb93a1eca1787504bed95",
    bytes: 0,
};

#[derive(Debug, thiserror::Error)]
pub enum ModelFilesError {
    #[error("{0} is missing and --offline is set; download it first or run without --offline")]
    MissingOffline(String),
    #[error("cannot use model directory {dir}: {source}")]
    Dir { dir: String, source: std::io::Error },
    #[error("download of {file} failed after {attempts} attempts: {reason}")]
    Download { file: String, attempts: u32, reason: String },
    #[error("{file} does not match the expected checksum (expected {expected}, got {actual}); delete it and start again")]
    Checksum { file: String, expected: &'static str, actual: String },
    #[error("cannot read or write {file}: {source}")]
    Io { file: String, source: std::io::Error },
}

#[derive(Debug, Clone)]
pub struct ModelFiles {
    pub model: PathBuf,
    pub tokenizer: PathBuf,
    pub config: PathBuf,
}

/// Make sure the three files are in `dir` and intact. Downloads what is missing unless `offline`.
pub async fn ensure_model_files(dir: &Path, offline: bool) -> Result<ModelFiles, ModelFilesError> {
    tokio::fs::create_dir_all(dir).await.map_err(|source| ModelFilesError::Dir { dir: dir.display().to_string(), source })?;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| ModelFilesError::Download { file: "(client)".into(), attempts: 0, reason: e.to_string() })?;
    let mut paths = Vec::new();
    for a in [&CONFIG, &TOKENIZER, &MODEL] {
        paths.push(ensure_one(&client, dir, a, offline).await?);
    }
    let mut it = paths.into_iter();
    // order matches the array above; the three `next()` calls cannot fail
    let (config, tokenizer, model) = (it.next().unwrap_or_default(), it.next().unwrap_or_default(), it.next().unwrap_or_default());
    Ok(ModelFiles { model, tokenizer, config })
}

async fn ensure_one(client: &reqwest::Client, dir: &Path, a: &Artifact, offline: bool) -> Result<PathBuf, ModelFilesError> {
    let dest = dir.join(a.local);
    let tmp = dir.join(format!("{}.part", a.local));
    // a half-written file from an earlier crash is never trusted
    let _ = tokio::fs::remove_file(&tmp).await;
    if dest.exists() {
        let actual = sha256_of(&dest).await.map_err(|source| ModelFilesError::Io { file: a.local.into(), source })?;
        if actual == a.sha256 {
            return Ok(dest);
        }
        return Err(ModelFilesError::Checksum { file: a.local.into(), expected: a.sha256, actual });
    }
    if offline {
        return Err(ModelFilesError::MissingOffline(dest.display().to_string()));
    }
    let url = format!("https://huggingface.co/{REPO}/resolve/{REVISION}/{}", a.remote);
    const ATTEMPTS: u32 = 3;
    let mut last = String::new();
    for attempt in 1..=ATTEMPTS {
        match download(client, &url, &tmp, a).await {
            Ok(()) => {
                tokio::fs::rename(&tmp, &dest).await.map_err(|source| ModelFilesError::Io { file: a.local.into(), source })?;
                tracing::info!("downloaded {} ({} bytes)", a.local, a.bytes);
                return Ok(dest);
            }
            Err(DownloadFailure::Checksum(actual)) => {
                let _ = tokio::fs::remove_file(&tmp).await;
                return Err(ModelFilesError::Checksum { file: a.local.into(), expected: a.sha256, actual });
            }
            Err(DownloadFailure::Other(reason)) => {
                tracing::warn!("download of {} failed (attempt {attempt}/{ATTEMPTS}): {reason}", a.local);
                last = reason;
                let _ = tokio::fs::remove_file(&tmp).await;
                if attempt < ATTEMPTS {
                    tokio::time::sleep(Duration::from_secs(2u64.pow(attempt))).await;
                }
            }
        }
    }
    Err(ModelFilesError::Download { file: a.local.into(), attempts: ATTEMPTS, reason: last })
}

enum DownloadFailure {
    Checksum(String),
    Other(String),
}

async fn download(client: &reqwest::Client, url: &str, tmp: &Path, a: &Artifact) -> Result<(), DownloadFailure> {
    let other = |e: &dyn std::fmt::Display| DownloadFailure::Other(e.to_string());
    let mut resp = client.get(url).send().await.map_err(|e| other(&e))?;
    if !resp.status().is_success() {
        return Err(DownloadFailure::Other(format!("{url} answered {}", resp.status())));
    }
    let mut out = tokio::fs::File::create(tmp).await.map_err(|e| other(&e))?;
    let mut hasher = Sha256::new();
    let mut written: u64 = 0;
    while let Some(chunk) = resp.chunk().await.map_err(|e| other(&e))? {
        hasher.update(&chunk);
        out.write_all(&chunk).await.map_err(|e| other(&e))?;
        written += chunk.len() as u64;
    }
    out.flush().await.map_err(|e| other(&e))?;
    if a.bytes > 0 && written != a.bytes {
        return Err(DownloadFailure::Other(format!("got {written} bytes, expected {}", a.bytes)));
    }
    let actual = format!("{:x}", hasher.finalize());
    if actual != a.sha256 {
        return Err(DownloadFailure::Checksum(actual));
    }
    Ok(())
}

async fn sha256_of(path: &Path) -> std::io::Result<String> {
    let path = path.to_owned();
    tokio::task::spawn_blocking(move || {
        use std::io::Read;
        let mut f = std::fs::File::open(path)?;
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        Ok(format!("{:x}", h.finalize()))
    })
    .await
    .map_err(std::io::Error::other)?
}
