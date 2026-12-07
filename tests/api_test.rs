mod common;
use axum::{body::Body, http::{Request, StatusCode}, Router};
use common::{vector_for, Mock};
use omni_embeddings::routes::{create_router, RouterConfig};
use omni_embeddings::{Engine, EngineConfig};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;
use tower::ServiceExt;

fn app_with(mock: Arc<Mock>, cfg: RouterConfig, ecfg: EngineConfig) -> Router {
    create_router(Arc::new(Engine::new(mock, ecfg)), cfg)
}

fn app(mock: Arc<Mock>) -> Router {
    app_with(mock, RouterConfig::default(), EngineConfig::default())
}

async fn call(app: &Router, method: &str, path: &str, body: serde_json::Value, key: Option<&str>) -> (StatusCode, serde_json::Value) {
    let mut req = Request::builder().method(method).uri(path).header("content-type", "application/json");
    if let Some(k) = key {
        req = req.header("authorization", format!("Bearer {k}"));
    }
    let resp = app.clone().oneshot(req.body(Body::from(body.to_string())).unwrap()).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 10_000_000).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null))
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

#[tokio::test]
async fn a_repeated_text_is_answered_from_the_cache() {
    let mock = Mock::new();
    let app = app(mock.clone());
    for _ in 0..3 {
        let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["hello"]}), None).await;
        assert_eq!(s, StatusCode::OK);
    }
    assert_eq!(mock.call_count.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn the_same_new_text_asked_at_once_is_computed_once() {
    let mock = Mock::slow(Duration::from_millis(150));
    let app = app(mock.clone());
    let reqs = (0..8).map(|_| call(&app, "POST", "/embed", serde_json::json!({"inputs": ["same text"]}), None));
    let results = futures::future::join_all(reqs).await;
    assert!(results.iter().all(|(s, _)| *s == StatusCode::OK));
    let texts: usize = mock.calls.lock().unwrap().iter().map(|c| c.1.len()).sum();
    assert_eq!(texts, 1, "eight identical concurrent requests must share one computation");
}

#[tokio::test]
async fn texts_arriving_together_share_a_backend_call() {
    let mock = Mock::new();
    let app = app(mock.clone());
    let reqs = (0..6).map(|i| call(&app, "POST", "/embed", serde_json::json!({"inputs": [format!("text number {i}")]}), None));
    futures::future::join_all(reqs).await;
    assert!(mock.call_count.load(Ordering::SeqCst) < 6, "calls: {}", mock.call_count.load(Ordering::SeqCst));
}

#[tokio::test]
async fn a_backend_failure_is_a_502_and_is_not_cached() {
    let mock = Mock::new();
    let app = app(mock.clone());
    mock.fail.store(true, Ordering::SeqCst);
    let (s, body) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["x"]}), None).await;
    assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(body["error"]["type"], "backend_error");
    let (s, _) = call(&app, "POST", "/v1/embeddings", serde_json::json!({"input": "x"}), None).await;
    assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR);
    mock.fail.store(false, Ordering::SeqCst);
    let (s, v) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["x"]}), None).await;
    assert_eq!(s, StatusCode::OK, "the failure must not have been remembered");
    assert_ne!(floats(&v[0]), vec![0.0; 8], "never a placeholder vector");
}

#[tokio::test]
async fn input_type_is_accepted_but_changes_nothing() {
    let mock = Mock::new();
    let app = app(mock.clone());
    let (_, q) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["hello"], "input_type": "query"}), None).await;
    let (_, p) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["hello"], "input_type": "passage"}), None).await;
    assert_eq!(q, p, "bge-m3 treats queries and passages the same");
    assert_eq!(mock.call_count.load(Ordering::SeqCst), 1, "so the second one is a cache hit");
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["hello"], "input_type": "other"}), None).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn normalize_flag_is_honoured() {
    let app = app(Mock::new());
    let (_, v) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["hello"]}), None).await;
    assert!((norm(&floats(&v[0])) - 1.0).abs() < 1e-5);
    let (_, raw) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["hello"], "normalize": false}), None).await;
    let expected: Vec<f64> = vector_for("hello").iter().map(|x| *x as f64).collect();
    assert_eq!(floats(&raw[0]), expected);
}

#[tokio::test]
async fn only_the_models_own_dimension_is_allowed() {
    let app = app(Mock::new());
    let (s, v) = call(&app, "POST", "/v1/embeddings", serde_json::json!({"input": "hi", "dimensions": 8}), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(floats(&v["data"][0]["embedding"]).len(), 8);
    for d in [4, 5, 16, 0] {
        let (s, body) = call(&app, "POST", "/v1/embeddings", serde_json::json!({"input": "hi", "dimensions": d}), None).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "dimensions {d}");
        assert!(body["error"]["message"].as_str().unwrap().contains("only supports 8"));
    }
}

#[tokio::test]
async fn bad_input_is_a_400_not_a_silent_drop() {
    let app = app(Mock::new());
    let (s, b) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["ok", 5, "also ok"]}), None).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(b["error"]["message"].as_str().unwrap().contains("input 1"));
    for body in [serde_json::json!({"inputs": []}), serde_json::json!({"inputs": [""]}), serde_json::json!({"inputs": ["   "]})] {
        let (s, _) = call(&app, "POST", "/embed", body, None).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
    }
}

#[tokio::test]
async fn limits_on_count_and_length() {
    let app = app_with(Mock::new(), RouterConfig::default(), EngineConfig { max_inputs_per_request: 3, max_chars_per_input: 10, ..Default::default() });
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["a", "b", "c", "d"]}), None).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["this is more than ten characters"]}), None).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn too_long_is_refused_unless_truncation_is_asked_for() {
    let app = app(Mock::new());
    let long = vec!["word"; 30].join(" ");
    let (s, b) = call(&app, "POST", "/embed", serde_json::json!({"inputs": [long.clone()]}), None).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(b["error"]["type"], "input_too_long");
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": [long], "truncate": true}), None).await;
    assert_eq!(s, StatusCode::OK);
}

#[tokio::test]
async fn openai_route_checks_the_model_and_reports_usage() {
    let app = app(Mock::new());
    let (s, _) = call(&app, "POST", "/v1/embeddings", serde_json::json!({"input": "hi", "model": "other/model"}), None).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    let (s, v) = call(&app, "POST", "/v1/embeddings", serde_json::json!({"input": ["one two three", "four"], "model": "test/model"}), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["model"], "test/model");
    assert_eq!(v["data"][1]["index"], 1);
    assert_eq!(v["usage"]["prompt_tokens"], 4);
}

#[tokio::test]
async fn health_reflects_the_backend() {
    let mock = Mock::new();
    let app = app(mock.clone());
    let (s, b) = call(&app, "GET", "/health", serde_json::json!({}), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(b["status"], "ready");
    mock.fail.store(true, Ordering::SeqCst);
    let (s, b) = call(&app, "GET", "/health", serde_json::json!({}), None).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(b["status"], "unavailable");
}

#[tokio::test]
async fn api_key_protects_everything_but_health() {
    let app = app_with(Mock::new(), RouterConfig { api_key: Some("s3cret".into()), ..Default::default() }, EngineConfig::default());
    let body = serde_json::json!({"inputs": ["hi"]});
    assert_eq!(call(&app, "POST", "/embed", body.clone(), None).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(call(&app, "POST", "/embed", body.clone(), Some("wrong!")).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(call(&app, "POST", "/embed", body.clone(), Some("s3cret")).await.0, StatusCode::OK);
    assert_eq!(call(&app, "GET", "/models", serde_json::json!({}), None).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(call(&app, "GET", "/health", serde_json::json!({}), None).await.0, StatusCode::OK);
}

#[tokio::test]
async fn models_lists_what_is_really_served() {
    let app = app(Mock::new());
    let (s, b) = call(&app, "GET", "/v1/models", serde_json::json!({}), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(b["data"][0]["id"], "test/model");
    assert_eq!(b["data"][0]["dimension"], 8);
}

#[tokio::test]
async fn results_keep_the_order_of_the_inputs() {
    let app = app(Mock::new());
    let inputs: Vec<String> = (0..20).map(|i| format!("text {i}")).collect();
    let (_, v) = call(&app, "POST", "/embed", serde_json::json!({"inputs": inputs.clone(), "normalize": false}), None).await;
    for (i, t) in inputs.iter().enumerate() {
        let expected: Vec<f64> = vector_for(t).iter().map(|x| *x as f64).collect();
        assert_eq!(floats(&v[i]), expected, "input {i}");
    }
}

// ---- crash handling ----

#[tokio::test]
async fn a_panicking_backend_is_an_error_and_nobody_waits_forever() {
    let mock = Mock::new();
    let app = app(mock.clone());
    mock.panic.store(true, Ordering::SeqCst);
    for _ in 0..2 {
        // the second request is for the same text: a stale in-flight entry would make it wait forever
        let r = tokio::time::timeout(Duration::from_secs(5), call(&app, "POST", "/embed", serde_json::json!({"inputs": ["boom"]}), None)).await;
        let (s, body) = r.expect("a panic in the backend must not leave the request hanging");
        assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body["error"]["type"], "backend_error");
    }
    mock.panic.store(false, Ordering::SeqCst);
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["boom"]}), None).await;
    assert_eq!(s, StatusCode::OK, "the server keeps working after a backend panic");
}

#[tokio::test]
async fn waiters_on_the_same_text_all_get_the_failure() {
    let mock = Mock::slow(Duration::from_millis(100));
    let app = app(mock.clone());
    mock.fail.store(true, Ordering::SeqCst);
    let reqs = (0..5).map(|_| call(&app, "POST", "/embed", serde_json::json!({"inputs": ["same"]}), None));
    let results = tokio::time::timeout(Duration::from_secs(5), futures::future::join_all(reqs)).await.expect("no request may hang");
    assert!(results.iter().all(|(s, _)| *s == StatusCode::INTERNAL_SERVER_ERROR));
}

#[tokio::test]
async fn a_full_queue_is_a_503_with_retry_after() {
    let mock = Mock::slow(Duration::from_millis(300));
    let app = app_with(mock, RouterConfig::default(), EngineConfig { queue_depth: 1, max_batch_size: 1, ..Default::default() });
    let reqs = (0..12).map(|i| {
        let app = app.clone();
        async move {
            let req = Request::builder().method("POST").uri("/embed").header("content-type", "application/json")
                .body(Body::from(serde_json::json!({"inputs": [format!("text {i}")]}).to_string())).unwrap();
            app.oneshot(req).await.unwrap()
        }
    });
    let responses = tokio::time::timeout(Duration::from_secs(10), futures::future::join_all(reqs)).await.expect("overload must not hang");
    let rejected: Vec<_> = responses.iter().filter(|r| r.status() == StatusCode::SERVICE_UNAVAILABLE).collect();
    assert!(!rejected.is_empty(), "some of 12 simultaneous requests must be refused when the queue holds 1");
    assert!(rejected.iter().all(|r| r.headers().get("retry-after").is_some()));
    assert!(responses.iter().any(|r| r.status() == StatusCode::OK), "and some must still be served");
}

#[tokio::test]
async fn a_slow_request_is_a_504() {
    let mock = Mock::slow(Duration::from_millis(1500));
    let app = app_with(mock, RouterConfig::default(), EngineConfig { request_timeout: Duration::from_millis(100), ..Default::default() });
    let (s, body) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["slow"]}), None).await;
    assert_eq!(s, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(body["error"]["type"], "timeout");
}
