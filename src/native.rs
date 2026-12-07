use crate::backend::{Backend, Embedded};
use crate::error::EmbedError;
use crate::model::{known_family, InputKind, ModelSpec, Pooling};
use async_trait::async_trait;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::{bert, xlm_roberta};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::{Tokenizer, TruncationParams};
use tokio::sync::Semaphore;

enum Net {
    Xlmr(xlm_roberta::XLMRobertaModel),
    Bert(bert::BertModel),
}

/// Overrides for what the model's files do not say.
#[derive(Debug, Clone, Default)]
pub struct Overrides {
    pub pooling: Option<Pooling>,
    pub query_prefix: Option<String>,
    pub passage_prefix: Option<String>,
}

struct Inner {
    spec: ModelSpec,
    net: Net,
    /// Truncates to the model's context.
    tok_truncating: Tokenizer,
    /// Never truncates; lets the server refuse an input that is too long instead.
    tok_plain: Tokenizer,
    pad_id: u32,
    device: Device,
    /// Most padded tokens (batch size times the longest text) run through the model at once.
    max_batch_tokens: usize,
}

/// The model running inside this process (CPU, f32). Supports BERT and XLM-RoBERTa encoders
/// (multilingual-e5, bge-m3, ...). Texts are sorted by length and run in padded groups, so a short text is not padded to a long one.
pub struct NativeBackend {
    inner: Arc<Inner>,
    /// Inference is CPU bound and already uses every core, so by default one batch runs at a time.
    gate: Arc<Semaphore>,
}

fn read_json(path: &Path) -> anyhow::Result<serde_json::Value> {
    Ok(serde_json::from_slice(&std::fs::read(path).map_err(|e| anyhow::anyhow!("cannot read {}: {e}", path.display()))?)?)
}

fn weight_files(dir: &Path) -> anyhow::Result<(Vec<PathBuf>, bool)> {
    let index = dir.join("model.safetensors.index.json");
    if index.exists() {
        let idx = read_json(&index)?;
        let mut files: Vec<String> = idx["weight_map"].as_object().map(|m| m.values().filter_map(|v| v.as_str().map(String::from)).collect()).unwrap_or_default();
        files.sort();
        files.dedup();
        return Ok((files.into_iter().map(|f| dir.join(f)).collect(), true));
    }
    if dir.join("model.safetensors").exists() {
        return Ok((vec![dir.join("model.safetensors")], true));
    }
    if dir.join("pytorch_model.bin").exists() {
        return Ok((vec![dir.join("pytorch_model.bin")], false));
    }
    anyhow::bail!("no model.safetensors or pytorch_model.bin in {}", dir.display())
}

fn pooling_from_dir(dir: &Path) -> Option<Pooling> {
    let cfg = read_json(&dir.join("1_Pooling/config.json")).ok()?;
    if cfg["pooling_mode_cls_token"].as_bool() == Some(true) {
        Some(Pooling::Cls)
    } else if cfg["pooling_mode_mean_tokens"].as_bool() == Some(true) {
        Some(Pooling::Mean)
    } else {
        None
    }
}

impl NativeBackend {
    pub fn load(id: &str, dir: &Path, over: Overrides, max_batch_tokens: usize, workers: usize) -> anyhow::Result<Self> {
        let device = Device::Cpu;
        let cfg = read_json(&dir.join("config.json"))?;
        let model_type = cfg["model_type"].as_str().unwrap_or("").to_string();
        let hidden = cfg["hidden_size"].as_u64().ok_or_else(|| anyhow::anyhow!("config.json has no hidden_size"))? as usize;
        let mpe = cfg["max_position_embeddings"].as_u64().unwrap_or(512) as usize;

        let family = known_family(id);
        let pooling = over.pooling.or_else(|| family.as_ref().map(|f| f.pooling)).or_else(|| pooling_from_dir(dir)).ok_or_else(|| {
            anyhow::anyhow!("do not know how to pool {id} (e5 uses mean, bge-m3 uses the first token): pass --pooling mean|cls")
        })?;
        let query_prefix = over.query_prefix.or_else(|| family.as_ref().map(|f| f.query_prefix.to_string())).unwrap_or_default();
        let passage_prefix = over.passage_prefix.or_else(|| family.as_ref().map(|f| f.passage_prefix.to_string())).unwrap_or_default();

        let (files, safetensors) = weight_files(dir)?;
        let vb = if safetensors {
            // SAFETY: the files are model weights we only read, and they are not modified while the server runs.
            unsafe { VarBuilder::from_mmaped_safetensors(&files, DType::F32, &device)? }
        } else {
            VarBuilder::from_pth(&files[0], DType::F32, &device)?
        };

        let (net, max_tokens, pad_id) = match model_type.as_str() {
            "xlm-roberta" => {
                let c: xlm_roberta::Config = serde_json::from_value(cfg.clone())?;
                let pad = c.pad_token_id;
                let vb = if vb.contains_tensor("embeddings.word_embeddings.weight") { vb } else { vb.pp("roberta") };
                // positions start after the padding index, which takes two of the position slots
                (Net::Xlmr(xlm_roberta::XLMRobertaModel::new(&c, vb)?), mpe.saturating_sub(2), pad)
            }
            "bert" => {
                let c: bert::Config = serde_json::from_value(cfg.clone())?;
                let pad = c.pad_token_id as u32;
                (Net::Bert(bert::BertModel::load(vb, &c)?), mpe, pad)
            }
            other => anyhow::bail!("unsupported model_type {other:?}: this server runs bert and xlm-roberta encoders"),
        };

        let mut tok_plain = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
        tok_plain.with_padding(None);
        tok_plain.with_truncation(None).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
        let mut tok_truncating = tok_plain.clone();
        tok_truncating
            .with_truncation(Some(TruncationParams { max_length: max_tokens, ..Default::default() }))
            .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;

        let spec = ModelSpec { id: id.to_string(), dimension: hidden, max_tokens, pooling, query_prefix, passage_prefix, matryoshka_dims: vec![] };
        Ok(Self {
            inner: Arc::new(Inner { spec, net, tok_truncating, tok_plain, pad_id, device, max_batch_tokens: max_batch_tokens.max(64) }),
            gate: Arc::new(Semaphore::new(workers.max(1))),
        })
    }
}

impl Inner {
    fn run(&self, texts: &[String], kind: InputKind, truncate: bool) -> Result<Vec<Embedded>, EmbedError> {
        let prefixed: Vec<String> = texts.iter().map(|t| self.spec.prefixed(t, kind)).collect();
        let tok = if truncate { &self.tok_truncating } else { &self.tok_plain };
        let encs = tok.encode_batch(prefixed, true).map_err(|e| EmbedError::Backend(format!("tokenizer: {e}")))?;
        let ids: Vec<&[u32]> = encs.iter().map(|e| e.get_ids()).collect();
        if !truncate {
            if let Some(i) = ids.iter().position(|v| v.len() > self.spec.max_tokens) {
                return Err(EmbedError::TooLong(format!(
                    "input {i} is {} tokens; {} accepts at most {} (send truncate=true to cut it)",
                    ids[i].len(), self.spec.id, self.spec.max_tokens
                )));
            }
        }

        // longest first, so each group is padded only to its own longest text
        let mut order: Vec<usize> = (0..ids.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(ids[i].len()));
        let mut out: Vec<Option<Embedded>> = (0..ids.len()).map(|_| None).collect();
        let mut start = 0;
        while start < order.len() {
            let longest = ids[order[start]].len().max(1);
            let mut end = start + 1;
            while end < order.len() && (end - start + 1) * longest <= self.max_batch_tokens {
                end += 1;
            }
            let group = &order[start..end];
            let vectors = self.forward(&group.iter().map(|&i| ids[i]).collect::<Vec<_>>(), longest).map_err(|e| EmbedError::Backend(e.to_string()))?;
            for (&i, v) in group.iter().zip(vectors) {
                out[i] = Some(Embedded { vector: v, tokens: ids[i].len() });
            }
            start = end;
        }
        Ok(out.into_iter().map(|o| o.expect("every text is in exactly one group")).collect())
    }

    fn forward(&self, seqs: &[&[u32]], len: usize) -> candle_core::Result<Vec<Vec<f32>>> {
        let b = seqs.len();
        let mut flat = Vec::with_capacity(b * len);
        let mut mask = Vec::with_capacity(b * len);
        for s in seqs {
            flat.extend_from_slice(s);
            mask.extend(std::iter::repeat_n(1u32, s.len()));
            flat.extend(std::iter::repeat_n(self.pad_id, len - s.len()));
            mask.extend(std::iter::repeat_n(0u32, len - s.len()));
        }
        let input_ids = Tensor::from_vec(flat, (b, len), &self.device)?;
        let attention = Tensor::from_vec(mask, (b, len), &self.device)?;
        let types = input_ids.zeros_like()?;
        let hidden = match &self.net {
            Net::Xlmr(m) => m.forward(&input_ids, &attention, &types, None, None, None)?,
            Net::Bert(m) => m.forward(&input_ids, &types, Some(&attention))?,
        };
        let pooled = match self.spec.pooling {
            Pooling::Cls => hidden.narrow(1, 0, 1)?.squeeze(1)?,
            Pooling::Mean => {
                let m = attention.to_dtype(DType::F32)?.unsqueeze(2)?;
                let summed = hidden.broadcast_mul(&m)?.sum(1)?;
                let counts = m.sum(1)?.clamp(1e-9, f64::MAX)?;
                summed.broadcast_div(&counts)?
            }
        };
        pooled.to_vec2::<f32>()
    }
}

#[async_trait]
impl Backend for NativeBackend {
    fn spec(&self) -> &ModelSpec {
        &self.inner.spec
    }

    async fn embed(&self, texts: Vec<String>, kind: InputKind, truncate: bool) -> Result<Vec<Embedded>, EmbedError> {
        let _permit = self.gate.clone().acquire_owned().await.map_err(|_| EmbedError::Unavailable("server is shutting down".into()))?;
        let inner = self.inner.clone();
        tokio::task::spawn_blocking(move || inner.run(&texts, kind, truncate))
            .await
            .map_err(|e| EmbedError::Backend(format!("inference task failed: {e}")))?
    }

    async fn ready(&self) -> Result<(), EmbedError> {
        // The model is loaded in this process, so it is ready as soon as the server is.
        Ok(())
    }

    fn describe(&self) -> String {
        format!("native {:?} inference, {} dimensions, {:?} pooling", match &self.inner.net { Net::Xlmr(_) => "xlm-roberta", Net::Bert(_) => "bert" }, self.inner.spec.dimension, self.inner.spec.pooling)
    }
}
