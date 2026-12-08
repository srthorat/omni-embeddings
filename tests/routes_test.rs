mod common;
use axum::{body::Body, http::{Request, StatusCode}, Router};
use base64::Engine as _;
use common::Mock;
use omni_embeddings::routes::{create_router, RouterConfig};
use omni_embeddings::{Engine, EngineConfig};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tower::ServiceExt;

fn app_with(mock: Arc<Mock>) -> Router {
    create_router(Arc::new(Engine::new(mock, EngineConfig::default())), RouterConfig::default())
}

fn app() -> Router {
    app_with(Mock::new())
}

/// Like `call` in api_test.rs, but returns the body exactly as it was sent.
async fn call_raw(app: &Router, method: &str, path: &str, body: serde_json::Value) -> (StatusCode, Vec<u8>) {
    let req = Request::builder().method(method).uri(path).header("content-type", "application/json");
    let resp = app.clone().oneshot(req.body(Body::from(body.to_string())).unwrap()).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 10_000_000).await.unwrap();
    (status, bytes.to_vec())
}

async fn call(app: &Router, method: &str, path: &str, body: serde_json::Value) -> (StatusCode, serde_json::Value) {
    let (status, bytes) = call_raw(app, method, path, body).await;
    (status, serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null))
}

fn f32_bits(v: &serde_json::Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| (x.as_f64().unwrap() as f32).to_bits()).collect()
}

fn decoded_bits(v: &serde_json::Value) -> Vec<u32> {
    let bytes = base64::engine::general_purpose::STANDARD.decode(v.as_str().expect("embedding must be a string")).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).to_bits()).collect()
}

const TEXTS: [&str; 3] = ["one two three", "four", "a rather different text"];

#[tokio::test]
async fn floats_are_written_as_f32_not_widened_to_f64() {
    let app = app();
    let (s, openai) = call_raw(&app, "POST", "/v1/embeddings", serde_json::json!({"input": TEXTS})).await;
    assert_eq!(s, StatusCode::OK);
    let (s, tei) = call_raw(&app, "POST", "/embed", serde_json::json!({"inputs": TEXTS})).await;
    assert_eq!(s, StatusCode::OK);

    // each vector must appear in the OpenAI body in exactly the text /embed uses for it
    let openai_text = String::from_utf8(openai).unwrap();
    let tei_text = String::from_utf8(tei).unwrap();
    let rows: Vec<&str> = tei_text.trim_start_matches("[[").trim_end_matches("]]").split("],[").collect();
    assert_eq!(rows.len(), TEXTS.len());
    for row in rows {
        assert!(openai_text.contains(&format!("\"embedding\":[{row}]")), "missing {row} in {openai_text}");
    }
    // an f32 prints with at most 9 significant digits; one widened to f64 prints 16 or 17
    let longest = openai_text.split(|c: char| !c.is_ascii_digit()).map(str::len).max().unwrap();
    assert!(longest <= 9, "a number with {longest} digits in {openai_text}");
    // the envelope is about 45 bytes per item plus about 100 for the rest
    assert!(openai_text.len() <= tei_text.len() + 64 * TEXTS.len() + 160, "openai {} bytes, /embed {} bytes", openai_text.len(), tei_text.len());
}

#[tokio::test]
async fn the_response_keeps_the_openai_shape() {
    let (s, v) = call(&app(), "POST", "/v1/embeddings", serde_json::json!({"input": ["one two three", "four"]})).await;
    assert_eq!(s, StatusCode::OK);
    let embedding = |i: usize| v["data"][i]["embedding"].clone();
    assert_eq!(embedding(0).as_array().unwrap().len(), 8);
    let expected = serde_json::json!({
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": embedding(0)}, {"object": "embedding", "index": 1, "embedding": embedding(1)}],
        "model": "test/model",
        "usage": {"prompt_tokens": 4, "total_tokens": 4},
    });
    assert_eq!(v, expected, "no field may be added, dropped or renamed");
}

#[tokio::test]
async fn base64_holds_the_same_f32_values_as_the_float_form() {
    let app = app();
    let (s, float) = call(&app, "POST", "/v1/embeddings", serde_json::json!({"input": TEXTS})).await;
    assert_eq!(s, StatusCode::OK);
    let (s, b64) = call(&app, "POST", "/v1/embeddings", serde_json::json!({"input": TEXTS, "encoding_format": "base64"})).await;
    assert_eq!(s, StatusCode::OK);
    for i in 0..TEXTS.len() {
        let item = &b64["data"][i];
        let text = item["embedding"].as_str().unwrap();
        assert_eq!(text.len(), 44, "8 floats are 32 bytes, which is 44 base64 characters with padding");
        assert!(text.ends_with('='), "padding is kept");
        assert_eq!(decoded_bits(&item["embedding"]), f32_bits(&float["data"][i]["embedding"]), "input {i}");
        assert_eq!(item["index"], i);
        assert_eq!(item["object"], "embedding");
    }
    assert_eq!(b64["usage"], float["usage"]);
    assert_eq!(b64["model"], float["model"]);
}

#[tokio::test]
async fn float_is_the_default_encoding() {
    let app = app();
    let (s, default) = call_raw(&app, "POST", "/v1/embeddings", serde_json::json!({"input": TEXTS})).await;
    assert_eq!(s, StatusCode::OK);
    for format in [serde_json::json!("float"), serde_json::Value::Null] {
        let (s, body) = call_raw(&app, "POST", "/v1/embeddings", serde_json::json!({"input": TEXTS, "encoding_format": format})).await;
        assert_eq!(s, StatusCode::OK, "encoding_format {format}");
        assert_eq!(body, default, "encoding_format {format}");
    }
}

#[tokio::test]
async fn an_unknown_encoding_format_is_a_400() {
    let mock = Mock::new();
    let app = app_with(mock.clone());
    for bad in ["hex", "Base64", ""] {
        let (s, body) = call(&app, "POST", "/v1/embeddings", serde_json::json!({"input": "hi", "encoding_format": bad})).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "encoding_format {bad:?}");
        assert_eq!(body["error"]["type"], "invalid_request");
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.contains("\"float\"") && message.contains("\"base64\""), "{message}");
    }
    assert_eq!(mock.call_count.load(Ordering::SeqCst), 0, "a bad request must not reach the model");
}

#[tokio::test]
async fn health_still_reports_cache_counts() {
    let app = app();
    call(&app, "POST", "/embed", serde_json::json!({"inputs": ["hello"]})).await;
    let (s, b) = call(&app, "GET", "/health", serde_json::json!({})).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(b["status"], "ready");
    for field in ["entries", "hits", "misses", "hit_rate"] {
        assert!(b["cache"][field].is_number(), "cache.{field} in {b}");
    }
}
