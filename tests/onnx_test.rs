//! Tests that run the real model. They need the model files, so they are `#[ignore]`d in a plain `cargo test`:
//!
//!   OMNI_TEST_MODEL_DIR=models/bge-m3-int8 cargo test --release --test onnx_test -- --ignored
//!
//! (make the reference files with scripts/reference.py and scripts/reference_onnx.py)
use omni_embeddings::backend::Backend;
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
            OnnxBackend::load(&files, 4, 8192, 1, 1, true).expect("model loads")
        })
        .join()
        .expect("loading thread")
    })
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
    for (text, want) in reference("tests/reference-bge-m3-int8.json") {
        let out = backend().embed(vec![text.clone()], true).await.unwrap();
        let cos = cosine(&out[0].as_ref().unwrap().vector, &want);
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
        let out = backend().embed(vec![text.clone()], true).await.unwrap();
        let cos = cosine(&out[0].as_ref().unwrap().vector, &want);
        assert!(cos > 0.97, "cosine {cos} vs fp32 for {:?}", text.chars().take(20).collect::<String>());
    }
}

#[tokio::test]
#[ignore = "needs the model files"]
async fn a_batch_gives_the_same_vectors_in_the_same_order() {
    let cases = reference("tests/reference-bge-m3-int8.json");
    let texts: Vec<String> = cases.iter().map(|c| c.0.clone()).collect();
    let batch = backend().embed(texts, true).await.unwrap();
    assert_eq!(batch.len(), cases.len());
    for (out, (text, _)) in batch.iter().zip(&cases) {
        // int8 activations are scaled per batch, so padding moves a vector slightly (0.978 measured on arm64, which is why
        // the server runs texts one at a time unless --batch is given); a wrong order moves it a lot
        let single = backend().embed(vec![text.clone()], true).await.unwrap();
        let cos = cosine(&out.as_ref().unwrap().vector, &single[0].as_ref().unwrap().vector);
        assert!(cos > 0.97, "batching changed a vector (cosine {cos})");
    }
}

#[tokio::test]
#[ignore = "needs the model files"]
async fn whitespace_around_a_text_does_not_change_its_vector() {
    let a = backend().embed(vec!["hello world".into()], true).await.unwrap();
    let b = backend().embed(vec!["  hello world \n".into()], true).await.unwrap();
    assert!(cosine(&a[0].as_ref().unwrap().vector, &b[0].as_ref().unwrap().vector) > 0.999999);
}

#[tokio::test]
#[ignore = "needs the model files"]
async fn too_long_is_an_error_unless_truncating() {
    let max = backend().spec().max_tokens;
    let long = "word ".repeat(max + 200);
    // the long text is refused on its own; the short one batched with it is still embedded
    let out = backend().embed(vec![long.clone(), "a short text".into()], false).await.unwrap();
    match &out[0] {
        Err(EmbedError::TooLong(m)) => assert!(m.contains(&max.to_string()), "{m}"),
        other => panic!("expected TooLong, got {:?}", other.as_ref().map(|e| e.tokens)),
    }
    assert_eq!(out[1].as_ref().unwrap().vector.len(), 1024);
    let out = backend().embed(vec![long], true).await.unwrap();
    let first = out[0].as_ref().unwrap();
    assert_eq!(first.tokens, max, "truncated to exactly the model's context");
    assert_eq!(first.vector.len(), 1024);
}

#[tokio::test]
#[ignore = "needs the model files"]
async fn the_fast_lane_gives_the_same_vector_as_the_main_lane() {
    assert_eq!(backend().lanes(), 2);
    let a = backend().embed_in_lane(0, vec!["क्या आप बैटरी पॉड्स भी लगाते हैं?".into()], true).await.unwrap();
    let b = backend().embed_in_lane(1, vec!["क्या आप बैटरी पॉड्स भी लगाते हैं?".into()], true).await.unwrap();
    assert!(cosine(&a[0].as_ref().unwrap().vector, &b[0].as_ref().unwrap().vector) > 0.999999, "both lanes run the same model file on the same text");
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
    let err = OnnxBackend::load(&files, 1, 1024, 1, 0, true).err().expect("a broken model must not load");
    assert!(matches!(err, LoadError::Read { .. } | LoadError::Runtime(_)), "{err}");
    let missing = ModelFiles { model: good.join("nope.onnx"), tokenizer: good.join("tokenizer.json"), config: good.join("config.json") };
    assert!(OnnxBackend::load(&missing, 1, 1024, 1, 0, true).is_err());
    let no_cfg = ModelFiles { model: good.join("model_int8.onnx"), tokenizer: good.join("tokenizer.json"), config: bad.join("nothing.json") };
    assert!(matches!(OnnxBackend::load(&no_cfg, 1, 1024, 1, 0, true).err(), Some(LoadError::Read { .. })));
    let _ = std::fs::remove_dir_all(&bad);
}
