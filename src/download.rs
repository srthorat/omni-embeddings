use std::path::{Path, PathBuf};
use tokio::io::AsyncWriteExt;

/// Files a model directory needs. Weights are the first of these that exists on the hub.
const REQUIRED: &[&str] = &["config.json", "tokenizer.json"];
const WEIGHTS: &[&str] = &["model.safetensors", "pytorch_model.bin"];
const OPTIONAL: &[&str] = &["1_Pooling/config.json", "model.safetensors.index.json"];

/// Make sure `dir` holds the model `id` from the Hugging Face hub, downloading what is missing. Returns the directory.
pub async fn ensure_model_dir(id: &str, dir: Option<PathBuf>, cache_root: &Path) -> anyhow::Result<PathBuf> {
    let dir = dir.unwrap_or_else(|| cache_root.join(id.replace('/', "--")));
    tokio::fs::create_dir_all(&dir).await?;
    let client = reqwest::Client::builder().timeout(std::time::Duration::from_secs(3600)).build()?;
    for f in REQUIRED {
        fetch(&client, id, f, &dir, true).await?;
    }
    for f in OPTIONAL {
        let _ = fetch(&client, id, f, &dir, false).await;
    }
    if dir.join("model.safetensors.index.json").exists() {
        let idx: serde_json::Value = serde_json::from_slice(&tokio::fs::read(dir.join("model.safetensors.index.json")).await?)?;
        let mut files: Vec<String> = idx["weight_map"].as_object().map(|m| m.values().filter_map(|v| v.as_str().map(String::from)).collect()).unwrap_or_default();
        files.sort();
        files.dedup();
        for f in files {
            fetch(&client, id, &f, &dir, true).await?;
        }
    } else if !WEIGHTS.iter().any(|w| dir.join(w).exists()) {
        let mut got = false;
        for w in WEIGHTS {
            if fetch(&client, id, w, &dir, false).await.is_ok() {
                got = true;
                break;
            }
        }
        anyhow::ensure!(got, "no model weights found for {id} (looked for {WEIGHTS:?})");
    }
    Ok(dir)
}

async fn fetch(client: &reqwest::Client, id: &str, file: &str, dir: &Path, required: bool) -> anyhow::Result<()> {
    let dest = dir.join(file);
    if dest.exists() {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let url = format!("https://huggingface.co/{id}/resolve/main/{file}");
    let mut resp = client.get(&url).send().await?;
    if !resp.status().is_success() {
        anyhow::ensure!(!required, "{url} answered {}", resp.status());
        anyhow::bail!("{url} answered {}", resp.status());
    }
    let tmp = dest.with_extension("part");
    let mut out = tokio::fs::File::create(&tmp).await?;
    while let Some(chunk) = resp.chunk().await? {
        out.write_all(&chunk).await?;
    }
    out.flush().await?;
    tokio::fs::rename(&tmp, &dest).await?;
    tracing::info!("downloaded {file}");
    Ok(())
}
