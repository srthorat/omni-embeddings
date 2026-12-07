//! Checks the in-process model against vectors made by sentence-transformers (PyTorch).
//! Needs model files, so it only runs when told where they are:
//!
//!   OMNI_TEST_MODEL_ID=intfloat/multilingual-e5-small \
//!   OMNI_TEST_MODEL_DIR=models/intfloat--multilingual-e5-small \
//!   OMNI_TEST_REFERENCE=tests/reference-e5-small.json \
//!   cargo test --release --test native_parity -- --nocapture
//!
//! (make the reference file with scripts/reference.py)
use omni_embeddings::backend::Backend;
use omni_embeddings::model::InputKind;
use omni_embeddings::native::{NativeBackend, Overrides};
use omni_embeddings::EmbedError;
use std::path::PathBuf;

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64) * (*y as f64)).sum();
    let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb)
}

fn setup() -> Option<(NativeBackend, serde_json::Value)> {
    let (id, dir, reference) = (std::env::var("OMNI_TEST_MODEL_ID").ok()?, std::env::var("OMNI_TEST_MODEL_DIR").ok()?, std::env::var("OMNI_TEST_REFERENCE").ok()?);
    let backend = NativeBackend::load(&id, &PathBuf::from(dir), Overrides::default(), 8192, 1).expect("model loads");
    let reference = serde_json::from_slice(&std::fs::read(reference).unwrap()).unwrap();
    Some((backend, reference))
}

fn kind(c: &serde_json::Value) -> InputKind {
    if c["kind"] == "query" { InputKind::Query } else { InputKind::Passage }
}

fn vec_of(c: &serde_json::Value) -> Vec<f32> {
    c["vector"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

#[tokio::test]
async fn vectors_match_the_pytorch_reference() {
    let Some((b, reference)) = setup() else { eprintln!("skipped: OMNI_TEST_* not set"); return };
    for c in reference["cases"].as_array().unwrap() {
        let out = b.embed(vec![c["text"].as_str().unwrap().to_string()], kind(c), true).await.unwrap();
        let cos = cosine(&out[0].vector, &vec_of(c));
        assert!(cos > 0.99999, "cosine {cos} for {:?}", &c["text"].as_str().unwrap()[..20.min(c["text"].as_str().unwrap().len())]);
    }
}

#[tokio::test]
async fn a_batch_gives_the_same_vectors_as_one_at_a_time_in_the_same_order() {
    let Some((b, reference)) = setup() else { return };
    let cases = reference["cases"].as_array().unwrap();
    // passages only, so one backend call can carry them all: texts of very different lengths in one batch
    let passages: Vec<&serde_json::Value> = cases.iter().filter(|c| c["kind"] == "passage").collect();
    let texts: Vec<String> = passages.iter().map(|c| c["text"].as_str().unwrap().to_string()).collect();
    let batch = b.embed(texts, InputKind::Passage, true).await.unwrap();
    assert_eq!(batch.len(), passages.len());
    for (out, c) in batch.iter().zip(&passages) {
        assert!(cosine(&out.vector, &vec_of(c)) > 0.99999, "batch order or padding changed a vector");
    }
}

#[tokio::test]
async fn whitespace_around_a_text_does_not_change_its_vector() {
    let Some((b, _)) = setup() else { return };
    let plain = b.embed(vec!["hello world".into()], InputKind::Passage, true).await.unwrap();
    let padded = b.embed(vec!["  hello world \n".into()], InputKind::Passage, true).await.unwrap();
    assert!(cosine(&plain[0].vector, &padded[0].vector) > 0.999999);
}

#[tokio::test]
async fn too_long_is_an_error_unless_truncating() {
    let Some((b, _)) = setup() else { return };
    let max = b.spec().max_tokens;
    let long = "word ".repeat(max + 200);
    match b.embed(vec![long.clone()], InputKind::Passage, false).await {
        Err(EmbedError::TooLong(m)) => assert!(m.contains(&max.to_string()), "{m}"),
        other => panic!("expected TooLong, got {:?}", other.map(|v| v.len())),
    }
    let out = b.embed(vec![long], InputKind::Passage, true).await.unwrap();
    assert_eq!(out[0].tokens, max, "truncated to exactly the model's context");
    assert_eq!(out[0].vector.len(), b.spec().dimension);
}
