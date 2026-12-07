use crate::backend::{Backend, Embedded};
use crate::download::ModelFiles;
use crate::error::EmbedError;
use crate::model::{clean, ModelSpec, DIMENSION, MODEL_ID};
use async_trait::async_trait;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokenizers::{Tokenizer, TruncationParams};
use tokio::sync::Semaphore;

/// Why the server could not start with this model.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("cannot read {file}: {reason}")]
    Read { file: String, reason: String },
    #[error("unexpected model: {0}")]
    Model(String),
    #[error("onnx runtime: {0}")]
    Runtime(String),
    #[error("self-test failed: {0}")]
    SelfTest(String),
}

struct Inner {
    _env: ort::environment::Environment,
    spec: ModelSpec,
    session: Mutex<Session>,
    /// Truncates to the model's context.
    tok_truncating: Tokenizer,
    /// Never truncates; lets the server refuse an input that is too long instead.
    tok_plain: Tokenizer,
    pad_id: i64,
    /// Most padded tokens (batch size times the longest text) run through the model at once.
    max_batch_tokens: usize,
    /// Set when inference panicked or the runtime reported it is unusable. The server then stops serving and exits for its supervisor to restart.
    failed: AtomicBool,
}

/// bge-m3 (int8) running on ONNX Runtime inside this process. Texts are sorted by length and run in padded groups, so a short text
/// is not padded to a long one. Pooling is the first token (CLS), as the model requires.
pub struct OnnxBackend {
    inner: Arc<Inner>,
    /// One batch at a time by default: a batch already uses every core.
    gate: Arc<Semaphore>,
}

fn read_json(path: &std::path::Path) -> Result<serde_json::Value, LoadError> {
    let bytes = std::fs::read(path).map_err(|e| LoadError::Read { file: path.display().to_string(), reason: e.to_string() })?;
    serde_json::from_slice(&bytes).map_err(|e| LoadError::Read { file: path.display().to_string(), reason: format!("not valid JSON: {e}") })
}

fn rt<E: std::fmt::Display>(e: E) -> LoadError {
    LoadError::Runtime(e.to_string())
}

impl OnnxBackend {
    /// Load the model and prove it works by embedding a test text. Any problem is an error here, so the server never starts half-working.
    pub fn load(files: &ModelFiles, threads: usize, max_batch_tokens: usize, workers: usize) -> Result<Self, LoadError> {
        let cfg = read_json(&files.config)?;
        if cfg["model_type"].as_str() != Some("xlm-roberta") || cfg["hidden_size"].as_u64() != Some(DIMENSION as u64) {
            return Err(LoadError::Model(format!("config.json is not bge-m3 (model_type {:?}, hidden_size {:?})", cfg["model_type"], cfg["hidden_size"])));
        }
        let max_position = cfg["max_position_embeddings"].as_u64().unwrap_or(0) as usize;
        // positions start after the padding index, which takes two of the position slots
        let max_tokens = max_position.saturating_sub(2);
        if max_tokens < 512 {
            return Err(LoadError::Model(format!("max_position_embeddings {max_position} is too small")));
        }
        let pad_id = cfg["pad_token_id"].as_i64().unwrap_or(1);

        let mut tok_plain = Tokenizer::from_file(&files.tokenizer).map_err(|e| LoadError::Read { file: files.tokenizer.display().to_string(), reason: e.to_string() })?;
        tok_plain.with_padding(None);
        tok_plain.with_truncation(None).map_err(|e| LoadError::Model(format!("tokenizer: {e}")))?;
        let mut tok_truncating = tok_plain.clone();
        tok_truncating
            .with_truncation(Some(TruncationParams { max_length: max_tokens, ..Default::default() }))
            .map_err(|e| LoadError::Model(format!("tokenizer: {e}")))?;

        // one ONNX Runtime environment per process; it lives as long as the backend
        let env = ort::environment::init().with_name("omni-embeddings").build().map_err(rt)?;
        let session = Session::builder(&env)
            .map_err(rt)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(rt)?
            .with_intra_threads(threads.max(1))
            .map_err(rt)?
            .with_inter_threads(1)
            .map_err(rt)?
            .commit_from_file(&files.model)
            .map_err(|e| LoadError::Read { file: files.model.display().to_string(), reason: e.to_string() })?;

        let has_input = |n: &str| session.inputs().iter().any(|i| i.name() == n);
        if !has_input("input_ids") || !has_input("attention_mask") {
            return Err(LoadError::Model("the model has no input_ids / attention_mask inputs".into()));
        }
        if !session.outputs().iter().any(|o| o.name() == "last_hidden_state") {
            return Err(LoadError::Model("the model has no last_hidden_state output".into()));
        }

        let spec = ModelSpec { id: MODEL_ID.to_string(), dimension: DIMENSION, max_tokens };
        let backend = Self {
            inner: Arc::new(Inner { _env: env, spec, session: Mutex::new(session), tok_truncating, tok_plain, pad_id, max_batch_tokens: max_batch_tokens.max(64), failed: AtomicBool::new(false) }),
            gate: Arc::new(Semaphore::new(workers.max(1))),
        };
        backend.self_test()?;
        Ok(backend)
    }

    /// Embed a fixed text and check the answer is a usable vector: right size, finite, not all zero.
    fn self_test(&self) -> Result<(), LoadError> {
        let out = self.inner.run(&["self test".to_string()], true).map_err(|e| LoadError::SelfTest(e.to_string()))?;
        let v = &out.first().ok_or_else(|| LoadError::SelfTest("no vector returned".into()))?.vector;
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if v.len() != DIMENSION || !norm.is_finite() || norm < 1e-3 {
            return Err(LoadError::SelfTest(format!("got {} values with norm {norm}", v.len())));
        }
        Ok(())
    }

    /// True once inference has panicked or the runtime became unusable.
    pub fn has_failed(&self) -> bool {
        self.inner.failed.load(Ordering::SeqCst)
    }
}

impl Inner {
    fn run(&self, texts: &[String], truncate: bool) -> Result<Vec<Embedded>, EmbedError> {
        let cleaned: Vec<&str> = texts.iter().map(|t| clean(t)).collect();
        let tok = if truncate { &self.tok_truncating } else { &self.tok_plain };
        let encs = tok.encode_batch(cleaned, true).map_err(|e| EmbedError::Backend(format!("tokenizer: {e}")))?;
        let ids: Vec<&[u32]> = encs.iter().map(|e| e.get_ids()).collect();
        if !truncate {
            if let Some(i) = ids.iter().position(|v| v.len() > self.spec.max_tokens) {
                return Err(EmbedError::TooLong(format!(
                    "input {i} is {} tokens; {} accepts at most {} (send truncate=true to cut it)",
                    ids[i].len(),
                    self.spec.id,
                    self.spec.max_tokens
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
            let seqs: Vec<&[u32]> = group.iter().map(|&i| ids[i]).collect();
            let vectors = self.forward(&seqs, longest)?;
            for (&i, v) in group.iter().zip(vectors) {
                out[i] = Some(Embedded { vector: v, tokens: ids[i].len() });
            }
            start = end;
        }
        out.into_iter().map(|o| o.ok_or_else(|| EmbedError::Backend("internal error: a text was not embedded".into()))).collect()
    }

    fn forward(&self, seqs: &[&[u32]], len: usize) -> Result<Vec<Vec<f32>>, EmbedError> {
        let b = seqs.len();
        let mut flat: Vec<i64> = Vec::with_capacity(b * len);
        let mut mask: Vec<i64> = Vec::with_capacity(b * len);
        for s in seqs {
            flat.extend(s.iter().map(|&x| i64::from(x)));
            mask.extend(std::iter::repeat_n(1i64, s.len()));
            flat.extend(std::iter::repeat_n(self.pad_id, len - s.len()));
            mask.extend(std::iter::repeat_n(0i64, len - s.len()));
        }
        let shape = [b as i64, len as i64];
        let input_ids = Tensor::from_array((shape, flat)).map_err(|e| EmbedError::Backend(format!("input tensor: {e}")))?;
        let attention = Tensor::from_array((shape, mask)).map_err(|e| EmbedError::Backend(format!("input tensor: {e}")))?;

        // A panic inside the runtime must not take the process down mid-request or leave callers waiting: it becomes an error,
        // and the backend is marked failed so the server stops and its supervisor restarts it with a clean runtime.
        let guarded = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<Vec<f32>>, EmbedError> {
            let mut session = self.session.lock().map_err(|_| EmbedError::Backend("model session is unusable after an earlier failure".into()))?;
            let outputs = session
                .run(ort::inputs!["input_ids" => input_ids, "attention_mask" => attention])
                .map_err(|e| EmbedError::Backend(format!("onnx runtime: {e}")))?;
            let (shape, data) = outputs["last_hidden_state"]
                .try_extract_tensor::<f32>()
                .map_err(|e| EmbedError::Backend(format!("model output: {e}")))?;
            let dims: Vec<i64> = shape.iter().copied().collect();
            if dims.len() != 3 || dims[0] != b as i64 || dims[1] != len as i64 || dims[2] != DIMENSION as i64 {
                return Err(EmbedError::Backend(format!("model output has shape {dims:?}, expected [{b}, {len}, {DIMENSION}]")));
            }
            // the first token (CLS) of each sequence
            let mut vectors = Vec::with_capacity(b);
            for i in 0..b {
                let start = i * len * DIMENSION;
                let v = data.get(start..start + DIMENSION).ok_or_else(|| EmbedError::Backend("model output is shorter than its shape says".into()))?.to_vec();
                if v.iter().any(|x| !x.is_finite()) {
                    return Err(EmbedError::Backend("model produced a non-finite value".into()));
                }
                vectors.push(v);
            }
            Ok(vectors)
        }));
        match guarded {
            Ok(r) => r,
            Err(payload) => {
                self.failed.store(true, Ordering::SeqCst);
                let what = payload.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| payload.downcast_ref::<String>().cloned()).unwrap_or_else(|| "unknown panic".into());
                tracing::error!("inference panicked: {what}");
                Err(EmbedError::Backend("inference crashed; the server is restarting".into()))
            }
        }
    }
}

#[async_trait]
impl Backend for OnnxBackend {
    fn spec(&self) -> &ModelSpec {
        &self.inner.spec
    }

    async fn embed(&self, texts: Vec<String>, truncate: bool) -> Result<Vec<Embedded>, EmbedError> {
        if self.has_failed() {
            return Err(EmbedError::Unavailable("the model failed and the server is restarting".into()));
        }
        let _permit = self.gate.clone().acquire_owned().await.map_err(|_| EmbedError::Unavailable("server is shutting down".into()))?;
        let inner = self.inner.clone();
        tokio::task::spawn_blocking(move || inner.run(&texts, truncate))
            .await
            .map_err(|e| {
                self.inner.failed.store(true, Ordering::SeqCst);
                EmbedError::Backend(format!("inference task failed: {e}"))
            })?
    }

    async fn ready(&self) -> Result<(), EmbedError> {
        if self.has_failed() {
            Err(EmbedError::Unavailable("the model failed and the server is restarting".into()))
        } else {
            Ok(())
        }
    }

    fn describe(&self) -> String {
        format!("{} int8 on ONNX Runtime, {} dimensions, CLS pooling", MODEL_ID, DIMENSION)
    }
}
