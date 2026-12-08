//! Tests that run the real model. They need the model files, so they are `#[ignore]`d in a plain `cargo test`:
//!
//!   OMNI_TEST_MODEL_DIR=models/bge-m3-int8 cargo test --release --test onnx_test -- --ignored
//!
//! (make the reference files with scripts/reference.py and scripts/reference_onnx.py)
use omni_embeddings::backend::{Backend, Embedded};
use omni_embeddings::download::{ensure_model_files, ModelFiles};
use omni_embeddings::onnx::{LoadError, OnnxBackend};
use omni_embeddings::EmbedError;
use std::path::PathBuf;
use std::sync::OnceLock;

fn dir() -> PathBuf {
    PathBuf::from(std::env::var("OMNI_TEST_MODEL_DIR").expect("set OMNI_TEST_MODEL_DIR to the model directory"))
}

/// ONNX Runtime allows one environment per process, so every test shares one backend.
fn backend() -> &'static OnnxBackend {
    static B: OnceLock<OnnxBackend> = OnceLock::new();
    B.get_or_init(|| {
        // build the runtime on a plain thread: the tests themselves already run inside one
        std::thread::spawn(|| {
            let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
            let files = rt.block_on(ensure_model_files(&dir(), true)).expect("model files are present and intact");
            OnnxBackend::load(&files, 4, 8192, 1, true, true).expect("model loads")
        })
        .join()
        .expect("loading thread")
    })
}

/// Tokenize and embed in one lane, as the server does.
async fn embed_in(lane: usize, texts: &[&str], truncate: bool) -> Result<Vec<Embedded>, EmbedError> {
    let inputs = texts.iter().map(|t| backend().tokenize(t, truncate)).collect::<Result<Vec<_>, _>>()?;
    backend().embed_in_lane(lane, inputs).await
}

async fn embed(texts: &[&str], truncate: bool) -> Result<Vec<Embedded>, EmbedError> {
    embed_in(0, texts, truncate).await
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb)
}

fn reference(path: &str) -> Vec<(String, Vec<f32>)> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    v["cases"].as_array().unwrap().iter().map(|c| (c["text"].as_str().unwrap().to_string(), c["vector"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect())).collect()
}

#[tokio::test]
#[ignore = "needs the model files"]
async fn matches_python_onnxruntime_on_the_same_file() {
    // the reference computes every token in the last layer; this server computes the first only, and must still agree
    assert!(backend().is_trimmed(), "the last layer should have been trimmed for this model file");
    for (text, want) in reference("tests/reference-bge-m3-int8.json") {
        let out = embed(&[text.as_str()], true).await.unwrap();
        let cos = cosine(&out[0].vector, &want);
        // Same file, different ONNX Runtime build: int8 kernels can round a borderline value differently
        // (some texts land near 0.985), so this guards tokenizer/pooling bugs, which would give far less.
        assert!(cos > 0.98, "cosine {cos} for {:?}", text.chars().take(20).collect::<String>());
    }
}

#[tokio::test]
#[ignore = "needs the model files"]
async fn stays_close_to_the_fp32_pytorch_reference() {
    // int8 quantisation costs a little accuracy; this guards against the conversion or the pooling being wrong
    for (text, want) in reference("tests/reference-bge-m3.json") {
        let out = embed(&[text.as_str()], true).await.unwrap();
        let cos = cosine(&out[0].vector, &want);
        assert!(cos > 0.97, "cosine {cos} vs fp32 for {:?}", text.chars().take(20).collect::<String>());
    }
}

#[tokio::test]
#[ignore = "needs the model files"]
async fn a_batch_gives_the_same_vectors_in_the_same_order() {
    let cases = reference("tests/reference-bge-m3-int8.json");
    let texts: Vec<&str> = cases.iter().map(|c| c.0.as_str()).collect();
    let batch = embed(&texts, true).await.unwrap();
    assert_eq!(batch.len(), cases.len());
    for (out, (text, _)) in batch.iter().zip(&cases) {
        // int8 activations are scaled per batch, so padding moves a vector slightly (0.978 measured on arm64, which is why
        // the server runs texts one at a time unless --batch is given); a wrong order moves it a lot
        let single = embed(&[text.as_str()], true).await.unwrap();
        let cos = cosine(&out.vector, &single[0].vector);
        assert!(cos > 0.97, "batching changed a vector (cosine {cos})");
    }
}

#[tokio::test]
#[ignore = "needs the model files"]
async fn whitespace_around_a_text_does_not_change_its_vector() {
    let a = embed(&["hello world"], true).await.unwrap();
    let b = embed(&["  hello world \n"], true).await.unwrap();
    assert!(cosine(&a[0].vector, &b[0].vector) > 0.999999);
}

#[tokio::test]
#[ignore = "needs the model files"]
async fn too_long_is_an_error_unless_truncating() {
    let max = backend().spec().max_tokens;
    let long = "word ".repeat(max + 200);
    // a text that is too long is refused when it is tokenized, before it can wait for the model
    match backend().tokenize(&long, false) {
        Err(EmbedError::TooLong(m)) => assert!(m.contains(&max.to_string()), "{m}"),
        other => panic!("expected TooLong, got {:?}", other.map(|t| t.ids.len())),
    }
    let cut = backend().tokenize(&long, true).unwrap();
    assert!(cut.truncated);
    assert_eq!(cut.ids.len(), max, "truncated to exactly the model's context");
    assert!(!backend().tokenize("a short text", false).unwrap().truncated);
    let out = embed(&[long.as_str()], true).await.unwrap();
    assert_eq!(out[0].tokens, max);
    assert!(out[0].truncated);
    assert_eq!(out[0].vector.len(), 1024);
}

#[tokio::test]
#[ignore = "needs the model files"]
async fn the_fast_lane_gives_the_same_vector_as_the_main_lane() {
    assert_eq!(backend().lanes(), 2);
    let a = embed_in(0, &["क्या आप बैटरी पॉड्स भी लगाते हैं?"], true).await.unwrap();
    let b = embed_in(1, &["क्या आप बैटरी पॉड्स भी लगाते हैं?"], true).await.unwrap();
    assert!(cosine(&a[0].vector, &b[0].vector) > 0.999999, "both lanes run the same model file on the same text");
}

#[test]
#[ignore = "needs the model files"]
fn loading_a_broken_model_is_a_clear_error_not_a_panic() {
    // a model file that is not an ONNX model, next to a real config and tokenizer
    let good = dir();
    let bad = std::env::temp_dir().join(format!("omni-bad-model-{}", std::process::id()));
    std::fs::create_dir_all(&bad).unwrap();
    std::fs::write(bad.join("model_int8.onnx"), b"this is not an onnx file").unwrap();
    let files = ModelFiles { model: bad.join("model_int8.onnx"), tokenizer: good.join("tokenizer.json"), config: good.join("config.json") };
    // another test may already hold the process's one ONNX environment; either way this must return an error
    let err = OnnxBackend::load(&files, 1, 1024, 0, true, true).err().expect("a broken model must not load");
    assert!(matches!(err, LoadError::Read { .. } | LoadError::Runtime(_)), "{err}");
    let missing = ModelFiles { model: good.join("nope.onnx"), tokenizer: good.join("tokenizer.json"), config: good.join("config.json") };
    assert!(OnnxBackend::load(&missing, 1, 1024, 0, true, true).is_err());
    let no_cfg = ModelFiles { model: good.join("model_int8.onnx"), tokenizer: good.join("tokenizer.json"), config: bad.join("nothing.json") };
    assert!(matches!(OnnxBackend::load(&no_cfg, 1, 1024, 0, true, true).err(), Some(LoadError::Read { .. })));
    let _ = std::fs::remove_dir_all(&bad);
}
